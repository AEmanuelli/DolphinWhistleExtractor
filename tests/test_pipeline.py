import cv2
import numpy as np
import pandas as pd
import pytest
from scipy.io import wavfile

import predict_and_extract_online as pipeline
from conftest import SAMPLE_RATE, make_signal


class FakeDetector:
    """Stands in for the Keras model: flags every other window as a whistle."""
    image_size = (32, 24)

    def __init__(self, model_path=None):
        self.batches = []

    def predict(self, batch):
        self.batches.append(batch)
        scores = np.where(np.arange(len(batch)) % 2 == 0, 0.9, 0.1)
        return np.stack([1 - scores, scores], axis=1)


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setattr(pipeline, "WhistleDetector", FakeDetector)


def run(wav_file, out, **kwargs):
    kwargs.setdefault("end_time", None)
    kwargs.setdefault("max_workers", 1)
    return pipeline.process_predict_extract(str(wav_file.parent), str(out), model_path="unused", **kwargs)


def test_positive_scores_output_layouts():
    mask, scores = pipeline.positive_scores(np.array([[0.2], [0.7]]), 0.5)
    assert mask.tolist() == [False, True] and scores.tolist() == [0.2, 0.7]

    mask, scores = pipeline.positive_scores(np.array([[0.8, 0.2], [0.3, 0.7]]), 0.6)
    assert mask.tolist() == [False, True] and scores.tolist() == [0.2, 0.7]

    mask, _ = pipeline.positive_scores(np.array([[0.1, 0.5, 0.4], [0.5, 0.1, 0.4]]), 0.99)
    assert mask.tolist() == [True, False]


def test_prepare_image_batch():
    config = pipeline.ProcessingConfig(batch_duration=2, batch_size=5, cut_low_frequency=3, cut_high_frequency=20,
                                       image_normalize=True, save_positive_examples=False, image_size=(32, 24))
    images = [np.full((100, 120, 3), 255, dtype=np.uint8) for _ in range(3)]
    batch, time_info = pipeline.prepare_image_batch(images, 10.0, config)
    assert batch.shape == (3, 24, 32, 3) and batch.dtype == np.float32
    assert batch.max() == 1.0
    assert [(s, e) for _, s, e in time_info] == [(10.0, 10.4), (10.4, 10.8), (10.8, 11.2)]
    assert pipeline.prepare_image_batch([], 0, config)[1] == []


def test_pipeline_writes_predictions(wav_file, tmp_path, fake_model):
    out = tmp_path / "out"
    progress = []
    results = run(wav_file, out, batch_size=4, progress_callback=lambda pct, msg: progress.append(pct))

    stem = wav_file.stem
    # 4 s of audio: ten 0.4 s windows in batches of 4 (4 + 4 + 2); even indices of each batch are positive
    assert results == {wav_file.name: 5}
    df = pd.read_csv(out / stem / f"{stem}.wav_predictions.csv")
    assert list(df.columns) == list(pipeline.PREDICTION_COLUMNS)
    assert df["initial_point"].tolist() == [0.0, 0.8, 1.6, 2.4, 3.2]
    assert df["finish_point"].tolist() == [0.4, 1.2, 2.0, 2.8, 3.6]
    assert (df["file_name"] == wav_file.name).all()
    assert len(list((out / stem / "positive").glob("*.jpg"))) == 5
    assert progress == [100.0]


def test_pipeline_skips_processed_files(wav_file, tmp_path, fake_model):
    out = tmp_path / "out"
    assert run(wav_file, out) != {}
    assert run(wav_file, out) == {}


def test_pipeline_respects_time_range_and_threshold(wav_file, tmp_path, fake_model):
    results = run(wav_file, tmp_path / "a", start_time=1.0, end_time=2.0, save_positives=False)
    assert results == {wav_file.name: 1}  # two 0.4 s windows fit in [1, 2]; the fake model flags the first
    assert not (tmp_path / "a" / wav_file.stem / "positive").exists()

    assert run(wav_file, tmp_path / "b", binary_threshold=0.95) == {wav_file.name: 0}
    df = pd.read_csv(tmp_path / "b" / wav_file.stem / f"{wav_file.stem}.wav_predictions.csv")
    assert df.empty and list(df.columns) == list(pipeline.PREDICTION_COLUMNS)


def test_detector_sees_paper_spectrograms(wav_file, tmp_path, monkeypatch):
    import utils

    detector = FakeDetector()
    monkeypatch.setattr(pipeline, "WhistleDetector", lambda model_path: detector)
    run(wav_file, tmp_path / "out", batch_size=50, save=True)

    (batch,) = detector.batches
    assert batch.shape == (10, 24, 32, 3) and batch.dtype == np.float32 and batch.max() > 1  # raw 0-255
    fs, x = utils.prepare_audio(*reversed(utils.load_audio(str(wav_file))))
    # drawn at the 224x224 size of the dataset images, then resized to the model input
    expected = cv2.resize(utils.spectrogram_image(x[38400:76800], fs, size=(224, 224)), FakeDetector.image_size)
    assert np.array_equal(batch[1], expected.astype(np.float32))  # second window: 0.4-0.8 s
    assert len(list((tmp_path / "out" / wav_file.stem / "all").glob("*.jpg"))) == 10


def test_legacy_preset_uses_overlapping_windows(wav_file, tmp_path, monkeypatch):
    detector = FakeDetector()
    monkeypatch.setattr(pipeline, "WhistleDetector", lambda model_path: detector)
    results = run(wav_file, tmp_path / "out", batch_size=50, spectrogram="legacy", cut_high_freq=25)
    assert detector.batches[0].shape == (9, 24, 32, 3)  # 0.8 s windows every 0.4 s over 4 s
    assert results == {wav_file.name: 5}

    with pytest.raises(ValueError):
        run(wav_file, tmp_path / "other", spectrogram="unknown")


def test_torch_checkpoint_detector(tmp_path, wav_file):
    """The paper's VGG16 checkpoint format (.pt) is loaded and run end to end."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from torch import nn
    from torchvision import models

    backbone = models.vgg16(weights=None)
    state = {f"features.{k}": v for k, v in backbone.features.state_dict().items()}
    for name, layer in (("fc1", nn.Linear(25088, 50)), ("fc2", nn.Linear(50, 20)), ("out", nn.Linear(20, 2))):
        state.update({f"{name}.{k}": v for k, v in layer.state_dict().items()})
    checkpoint = tmp_path / "model.pt"
    torch.save({"model_state_dict": state, "img_size": 224,
                "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}}, checkpoint)

    detector = pipeline.load_detector(str(checkpoint))
    assert isinstance(detector, pipeline.TorchWhistleDetector) and detector.image_size == (224, 224)
    output = detector.predict(np.random.default_rng(0).uniform(0, 255, (2, 224, 224, 3)).astype(np.float32))
    assert output.shape == (2, 2) and np.allclose(output.sum(axis=1), 1, atol=1e-5)

    results = pipeline.process_predict_extract(str(wav_file.parent), str(tmp_path / "out"), end_time=1.0,
                                               model_path=str(checkpoint), max_workers=1, image_normalize=True)
    assert list(results) == [wav_file.name] and results[wav_file.name] is not None


def test_failed_file_is_not_marked_as_processed(wav_file, tmp_path, fake_model):
    broken = wav_file.parent / "broken.wav"
    broken.write_bytes(b"this is not audio")
    out = tmp_path / "out"

    results = run(wav_file, out)
    assert results["broken.wav"] is None
    assert results[wav_file.name] == 5
    assert not (out / "broken" / "broken.wav_predictions.csv").exists()


def test_specific_files_and_non_audio_are_filtered(wav_file, tmp_path, fake_model):
    other = wav_file.parent / "other.wav"
    wavfile.write(str(other), SAMPLE_RATE, make_signal(duration=1.0))
    (wav_file.parent / "notes.txt").write_text("not audio")

    results = run(wav_file, tmp_path / "out", specific_files=["other.wav", "missing.wav", "notes.txt", ""])
    assert list(results) == ["other.wav"]


def test_missing_recordings_folder_raises(tmp_path, fake_model):
    with pytest.raises(FileNotFoundError):
        pipeline.process_predict_extract(str(tmp_path / "nope"), str(tmp_path / "out"))


def test_cli_end_to_end_with_extraction(wav_file, tmp_path, fake_model, monkeypatch):
    pytest.importorskip("soundfile")
    import main

    monkeypatch.setattr(main, "CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr(main, "save_config", lambda config, config_path=None: None)
    model = tmp_path / "model.keras"
    model.write_bytes(b"")
    out = tmp_path / "out"

    code = main.main(["--recordings", str(wav_file.parent), "--saving_folder", str(out),
                      "--model_path", str(model), "--end_time", "-1", "--batch_size", "50",
                      "--max_workers", "1", "--save_p", "--extract"])
    assert code == 0
    assert (out / wav_file.stem / f"{wav_file.stem}.wav_predictions.csv").exists()
    assert (out / "extracted_audio").is_dir()


def test_detector_trained_on_an_audio_frontend_sees_its_images(wav_file, tmp_path, monkeypatch):
    import frontends
    import utils

    detector = FakeDetector()
    detector.frontend = "whiten"
    monkeypatch.setattr(pipeline, "WhistleDetector", lambda model_path: detector)
    run(wav_file, tmp_path / "out", batch_size=50)

    (batch,) = detector.batches
    fs, x = utils.prepare_audio(*reversed(utils.load_audio(str(wav_file))))
    expected = cv2.resize(frontends.window_images("whiten", x[None, 38400:76800], fs)[0], FakeDetector.image_size)
    assert np.array_equal(batch[1], np.repeat(expected[..., None], 3, axis=2).astype(np.float32))


def test_legacy_preset_records_window_duration_in_csv(wav_file, tmp_path, fake_model):
    out = tmp_path / "out_legacy"
    run(wav_file, out, batch_size=50, spectrogram="legacy", cut_high_freq=25)
    df = pd.read_csv(out / wav_file.stem / f"{wav_file.stem}.wav_predictions.csv")
    assert df["initial_point"].tolist()[:2] == [0.0, 0.8]
    assert df["finish_point"].tolist()[:2] == [0.8, 1.6]


def test_stem_collisions_across_extensions_do_not_overwrite(tmp_path, fake_model):
    sf = pytest.importorskip("soundfile")
    rec = tmp_path / "rec"
    rec.mkdir()
    sig = make_signal(duration=1.2)
    wavfile.write(str(rec / "same.wav"), SAMPLE_RATE, sig)
    sf.write(str(rec / "same.flac"), sig, SAMPLE_RATE)

    out = tmp_path / "out"
    results = pipeline.process_predict_extract(str(rec), str(out), end_time=None, max_workers=1, model_path="unused")
    assert set(results) == {"same.wav", "same.flac"}
    csvs = list(out.rglob("*_predictions.csv"))
    assert len(csvs) == 2
    # Running again skips both cleanly without reporting failures
    assert pipeline.process_predict_extract(str(rec), str(out), end_time=None, max_workers=1, model_path="unused") == {}


def test_cli_validation_rejects_bad_arguments(wav_file, tmp_path, monkeypatch):
    import main

    monkeypatch.setattr(main, "CONFIG_PATH", str(tmp_path / "config.json"))
    model = tmp_path / "m.keras"
    model.write_bytes(b"")
    base = ["--recordings", str(wav_file.parent), "--saving_folder", str(tmp_path / "out"), "--model_path", str(model)]
    for bad_args in (
        ["--threshold", "1.5"],
        ["--start_time", "-1"],
        ["--batch_size", "0"],
        ["--CLF", "-2"],
        ["--CLF", "25", "--CHF", "20"],
        ["--max_gap", "-0.5"],
        ["--min_duration", "5", "--max_duration", "2"],
    ):
        with pytest.raises(SystemExit) as exc:
            main.main(base + bad_args)
        assert exc.value.code == 2
