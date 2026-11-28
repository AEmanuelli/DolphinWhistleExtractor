"""Shared helpers for the whistle detection pipeline.

- interval handling (reading prediction CSVs, merging detections),
- audio loading and spectrogram image generation (the images fed to the CNN),
- small file-naming / CSV utilities.

Heavy optional dependencies (librosa, matplotlib) are imported lazily so that
importing this module stays cheap.
"""
import csv
import os
import re
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import spectrogram
from scipy.signal.windows import blackman

AUDIO_EXTENSIONS = (".wav", ".flac")


@dataclass(frozen=True)
class SpectrogramSettings:
    """How a recording is cut into windows and how each window becomes an image.

    The defaults are those of the OpenWhistle paper (arXiv:2609.34839, appendix B)
    and of its official code (github.com/sumbre-lab/OpenWhistle, cnn/utils/model.py):
    non-overlapping 0.4 s windows, log-power spectrogram with a 1024-sample
    Blackman window, FFT size 1024, hop 512, cropped to 2-22 kHz, min-max
    normalised and resized to the model input size.
    """
    window_duration: float = 0.4        # seconds of audio per image
    window_hop: float = 0.4             # seconds between the starts of two consecutive windows
    wlen: int = 1024                    # FFT window length (samples)
    nfft: int = 1024                    # FFT size
    stft_overlap: float = 0.5           # fraction of the FFT window shared by consecutive frames
    cut_low_frequency: float = 2.0      # kHz
    cut_high_frequency: float = 22.0    # kHz
    target_fs: Optional[int] = 96000    # recordings at another rate are resampled (None: never)
    image_size: Optional[Tuple[int, int]] = None  # (width, height); None: the model input size
    # True: samples are scaled to [-1, 1] before the spectrogram, as in the paper. This matters because
    # the 1e-19 floor added before the logarithm sets the darkest level, hence the contrast of the image.
    # False: native sample values (e.g. int16), as this repository did before following the paper.
    float_audio: bool = True

    @property
    def noverlap(self) -> int:
        """Number of samples shared by two consecutive FFT frames."""
        return self.wlen - round((1 - self.stft_overlap) * self.wlen)


PAPER_SPECTROGRAM = SpectrogramSettings()
# Settings of this repository before it was aligned with the paper (they follow the original
# MATLAB script Train_model/Create_dataset/save_spectrogram.m): 0.8 s windows every 0.4 s.
# Use them with models trained on such images (e.g. the older VGG .h5 models).
LEGACY_SPECTROGRAM = SpectrogramSettings(window_duration=0.8, window_hop=0.4, wlen=2048, nfft=2048,
                                         stft_overlap=0.2, cut_low_frequency=3.0, cut_high_frequency=20.0,
                                         target_fs=None, image_size=(1167, 875), float_audio=False)
SPECTROGRAM_PRESETS = {"paper": PAPER_SPECTROGRAM, "legacy": LEGACY_SPECTROGRAM}

# Legacy constants, used by the legacy helpers `process_audio_file` / `audio_to_spectrogram_images`.
WINDOW_DURATION = LEGACY_SPECTROGRAM.window_duration
WINDOW_HOP = LEGACY_SPECTROGRAM.window_hop
STFT_OVERLAP = LEGACY_SPECTROGRAM.stft_overlap

# =============================================================================
#********************* FUNCTIONS 
# =============================================================================

def name_saving_folder(base_folder):
    """
    Obtient le chemin absolu du dossier de sauvegarde en fonction du dossier de base fourni.

    Args:
        base_folder (str): Le chemin du dossier de base à partir duquel le dossier de sauvegarde doit être généré.

    Returns:
        str: Le chemin absolu du dossier de sauvegarde, en tenant compte du numéro de dossier incrémenté le cas échéant.
    """
    # Obtenir le chemin complet du dossier avec le suffixe "_last"
    saving_folder = os.path.join(os.path.dirname(base_folder), f"{os.path.basename(base_folder)}_last")

    # Vérifier si un autre dossier porte le même nom
    if os.path.exists(saving_folder):
        # Renommer le dossier existant pour remplacer "last" par le numéro correct
        existing_folders = [f for f in os.listdir(os.path.dirname(base_folder)) if f.startswith(os.path.basename(base_folder))]
        if existing_folders:
            # Filtrer les noms de dossiers qui ont un numéro valide
            valid_folders = [f for f in existing_folders if f.split('_')[-1].isdigit()]
            if valid_folders:
                # Obtenir le numéro le plus élevé parmi les dossiers valides
                latest_folder = max(valid_folders, key=lambda f: int(f.split('_')[-1]))
                folder_number = int(latest_folder.split('_')[-1]) + 1
            else:
                folder_number = 1
        else:
            folder_number = 1

        # Renommer le dossier existant
        os.rename(saving_folder, os.path.join(os.path.dirname(base_folder), f"{os.path.basename(base_folder)}_{folder_number}"))

    # Retourner le chemin absolu du dossier avec le suffixe "_last"
    return saving_folder

def count_lines_in_csv(csv_file_path):
    with open(csv_file_path, 'r') as file:
        reader = csv.reader(file)
        return sum(1 for row in reader)

#*********************  Whistle to video 
def convertir_texte_en_csv(fichier_texte, fichier_csv, delimiteur="\t", skip_lines = 1):
    """
    Convertit un fichier texte en fichier CSV en traitant une ligne sur deux.

    Args:
        fichier_texte (str): Chemin vers le fichier texte d'entrée.
        fichier_csv (str): Chemin vers le fichier CSV de sortie.
        delimiteur (str, optional): Délimiteur utilisé dans le fichier texte. Par défaut, '\t' (tabulation).
    """
    # Ouvrir le fichier texte en mode lecture
    with open(fichier_texte, 'r') as file:
        lignes = file.readlines()  # Lire toutes les lignes du fichier texte

    # Ouvrir le fichier CSV en mode écriture
    with open(fichier_csv, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)

        # Parcourir chaque ligne du fichier texte, en commençant par la deuxième ligne (indice 1)
        for i in range(skip_lines, len(lignes), skip_lines):
            ligne = lignes[i]  # Sélectionner la ligne correspondante
            # Séparer les données en colonnes en utilisant le délimiteur
            colonnes = ligne.strip().split(delimiteur)
            # Écrire les colonnes dans le fichier CSV
            writer.writerow(colonnes)

    print("Conversion terminée avec succès.")

def lire_csv_extraits(nom_fichier):
    """
    Read (start, end) intervals from a predictions CSV.

    The first line is a header. Rows are either ``start,end,...`` or
    ``file_name,start,end,...``; empty or malformed rows are ignored.
    """
    intervals = []
    with open(nom_fichier, newline='') as csvfile:
        reader = csv.reader(csvfile)
        next(reader, None)  # skip the header
        for row in reader:
            for first in (0, 1):  # with or without a leading file-name column
                try:
                    intervals.append((float(row[first]), float(row[first + 1])))
                    break
                except (ValueError, IndexError):
                    continue
    return intervals

def fusionner_intervalles(intervalles, hwindow=4):
    # Trier les intervalles par début (sans modifier la liste fournie)
    intervalles = sorted(intervalles, key=lambda x: x[0])
    
    # Initialiser la liste résultante
    intervalles_fusionnes = []
    
    # Parcourir les intervalles
    for intervalle in intervalles:
        debut, fin = intervalle
        
        # Arrondir la borne initiale à la seconde inférieure et convertir en entier
        debut_arrondi = int(debut) - hwindow
        
        # Arrondir la borne finale à la seconde supérieure et convertir en entier
        fin_arrondi = int(fin + 0.9999) + hwindow
        
        # Si la liste résultante est vide ou si l'intervalle ne se chevauche pas avec le dernier intervalle fusionné
        if not intervalles_fusionnes or debut_arrondi > intervalles_fusionnes[-1][1]:
            intervalles_fusionnes.append((debut_arrondi, fin_arrondi))
        else:
            # Fusionner l'intervalle avec le dernier intervalle fusionné
            intervalles_fusionnes[-1] = (intervalles_fusionnes[-1][0], max(intervalles_fusionnes[-1][1], fin_arrondi))
    
    # Le premier intervalle ne peut pas commencer avant le début de l'enregistrement
    if intervalles_fusionnes and intervalles_fusionnes[0][0] < 0:
        intervalles_fusionnes[0] = (0, intervalles_fusionnes[0][1])

    return intervalles_fusionnes


# FUNCTION TO EXTRACT AUDIO CLIPS FROM A CSV FILE, DEFINED WITH CHIARA FOR WAV2VEC PROJECT
def fusionner_intervalles_avec_seuil(intervalles, fusion_threshold=3, duration_threshold=3):
    """
    Fusionne les intervalles qui se chevauchent avec un seuil de fusion et une durée minimale.

    Args:
        intervalles (list): Une liste d'intervalles représentés par des tuples (début, fin).
        fusion_threshold (int, optional): Le seuil de fusion pour déterminer si deux intervalles peuvent être fusionnés. 
            Les intervalles dont la différence entre le début du deuxième intervalle et la fin du premier intervalle est inférieure ou égale à ce seuil seront fusionnés. 
            Par défaut, fusion_threshold est de 3.
        duration_threshold (int, optional): La durée minimale requise pour qu'un intervalle fusionné soit ajouté à la liste résultante. 
            Les intervalles dont la différence entre le début et la fin est supérieure à ce seuil seront ajoutés. 
            Par défaut, duration_threshold est de 3.

    Returns:
        list: Une liste d'intervalles fusionnés qui satisfont les critères de fusion et de durée minimale.
    """
    # Trier les intervalles par début (sans modifier la liste fournie)
    intervalles = sorted(intervalles, key=lambda x: x[0])
    
    # Initialiser la liste résultante
    intervalles_fusionnes = []
    
    # Initialiser le premier intervalle
    if not intervalles:
        return intervalles_fusionnes
    
    current_debut, current_fin = intervalles[0]
    
    # Parcourir les intervalles
    for intervalle in intervalles[1:]:
        debut, fin = intervalle
        
        # Vérifier si l'intervalle actuel peut être fusionné avec le précédent
        if debut - current_fin <= fusion_threshold:
            current_fin = max(current_fin, fin)
        else:
            if current_fin - current_debut > duration_threshold:
                intervalles_fusionnes.append((max(0, current_debut), current_fin))
            current_debut = debut
            current_fin = fin
    
    # Ajouter le dernier intervalle s'il dure plus de duration_threshold 
    if current_fin - current_debut > duration_threshold:
        intervalles_fusionnes.append((max(0, current_debut), current_fin))
    
    return intervalles_fusionnes


def build_sequences(intervalles, max_gap=6.0, min_duration=2.0, max_duration=20.0):
    """
    Group detections into whistle sequences, as in the OpenWhistle paper.

    Consecutive detections separated by less than ``max_gap`` seconds belong to
    the same sequence; a sequence is closed when adding a detection would make
    it longer than ``max_duration``; sequences shorter than ``min_duration``
    are dropped. Same rule as ``cnn/create_sequences_whistles.py`` of the
    official code (defaults: 6 s, 2 s, 20 s).

    Args:
        intervalles: list of (start, end) detections, in seconds.

    Returns:
        list of (start, end) sequences, rounded to 0.01 s.
    """
    sequences = []
    current = []
    previous_end = None

    def close():
        if not current:
            return
        start, end = current[0][0], max(fin for _, fin in current)
        if end - start >= min_duration:
            sequences.append((round(start, 2), round(end, 2)))

    for debut, fin in sorted(intervalles):
        new_group = previous_end is not None and (debut - previous_end) >= max_gap
        if current and not new_group:
            new_group = max(fin, max(f for _, f in current)) - current[0][0] > max_duration
        if new_group:
            close()
            current = []
        current.append((debut, fin))
        previous_end = fin
    close()
    return sequences


def trouver_fichier_video(fichier_csv, dossier_videos="/media/DOLPHIN/2023/"):
    """
    Finds a video file that corresponds to a given CSV file based on their date and time.

    Args:
        fichier_csv (str): The name of the CSV file.
        dossier_videos (str, optional): The directory where the video files are located. Defaults to "/media/DOLPHIN/2023/".

    Returns:
        str: The path of the video file that corresponds to the given CSV file.
            Returns None if no corresponding video file is found.
    """
    if not os.path.isdir(dossier_videos):
        return None
    elements_nom_csv = os.path.basename(fichier_csv).split("_")
    if len(elements_nom_csv) < 5:
        return None
    date_heure_csv = "_".join(elements_nom_csv[1:5])  # Format: "Aug_2023_0845"

    # Parcourir tous les fichiers vidéo dans le dossier
    for fichier_video in sorted(os.listdir(dossier_videos)):
        video_path = os.path.join(dossier_videos, fichier_video)
        if fichier_video.endswith(".mp4") and os.path.isfile(video_path):
            elements_nom_video = fichier_video.split("_")
            if len(elements_nom_video) < 5:
                continue
            date_heure_video = "_".join(elements_nom_video[1:5])  # Format: "Aug_2023_1645"
            if date_heure_csv == date_heure_video:
                return video_path

    print(f"Aucun fichier vidéo correspondant trouvé pour le fichier CSV {fichier_csv}")
    return None

#********************* Audio to Spectrogram

def spectrogram_f(samples, sample_rate, stride_ms = 5.0, 
                window_ms = 10.0, max_freq = np.inf, min_freq = 0):
    """
    Compute a spectrogram with consecutive Fourier transforms.

    Parameters
    ----------
    samples : waveform samples.
    sample_rate : acquisition frequency.
    stride_ms : overlap stride used in ms. The default is 5.0.
    window_ms : window used in ms. The default is 10.0.
    max_freq : frequency maximum. The default is np.inf.
    min_freq : frequency minimum. The default is 0.

    Returns
    -------
    specgram
    freqs 
    times

    """
    
    # Get number of points for each window and stride
    stride_size = int(0.001 * sample_rate * stride_ms)
    window_size = int(0.001 * sample_rate * window_ms)
    

    # Extract strided windows
    truncate_size = (len(samples) - window_size) % stride_size
    samples = samples[:len(samples) - truncate_size]
    nshape = (window_size, (len(samples) - window_size) // stride_size + 1)
    nstrides = (samples.strides[0], samples.strides[0] * stride_size)
    windows = np.lib.stride_tricks.as_strided(samples, shape = nshape, strides = nstrides)
    
    times = np.linspace(0, (len(samples)+truncate_size)/sample_rate, nshape[1])
    
    assert np.all(windows[:, 1] == samples[stride_size:(stride_size + window_size)])

    # Window weighting, squared Fast Fourier Transform (fft), scaling
    weighting = np.hanning(window_size)[:, None]
    
    fft = np.fft.rfft(windows * weighting, axis=0)
    fft = np.absolute(fft)
    fft = fft**2
    
    scale = np.sum(weighting**2) * sample_rate
    fft[1:-1, :] *= (2.0 / scale)
    fft[(0, -1), :] /= scale
    
    # Prepare fft frequency list
    freqs = float(sample_rate) / window_size * np.arange(fft.shape[0])
    
    # Select the spectogram window  
    ind_max = np.where(freqs <= max_freq)[0][-1] + 1
    ind_min = np.where(freqs >= min_freq)[0][0]
    freqs = freqs[ind_min:ind_max]
    
    # specgram = np.log(fft[ind_min:ind_max, :] + eps)
    specgram = fft[ind_min:ind_max, :]
        
    return specgram, freqs, times

def wav_to_spec(recording_path, stride_ms = 5.0, window_ms = 10.0, max_freq = np.inf, min_freq = 0, cut=None):
    """
    Function to get spectrogram from recording path directly. More effecient way to use the memory.

    Parameters
    ----------
    recording_path
    stride_ms : overlap stride used in ms. The default is 5.0.
    window_ms : window used in ms. The default is 10.0.
    max_freq : frequency maximum. The default is np.inf.
    min_freq : frequency minimum. The default is 0.
    cut : optional. Used for selecting a portion of the recording.
          Use a tuple (s_start, s_end) where s_start and s_end are 
          the beginning and the end of the section in seconds.

    Returns
    -------
    specgram
    freqs 
    times

    """
    
    sample_rate, samples = wavfile.read(recording_path)
    try:
        samples = samples[:,0]
    except IndexError:
        pass
    
    specgram, freqs, times = spectrogram_f(samples, sample_rate, stride_ms=stride_ms, window_ms=window_ms,
                                         max_freq=max_freq, min_freq=min_freq)
    
    if cut is not None:
        s_start, s_end = cut
        specgram = specgram[:,(times > s_start)&(times < s_end)]
        times = times[(times > s_start)&(times < s_end)]
    
    return specgram, freqs, times

def wav_to_spec_librosa(recording_path, stride_ms=5.0, window_ms=10.0, max_freq=np.inf, min_freq=0, cut=None):
    """
    Function to get spectrogram from recording path directly. More efficient way to use memory.

    Parameters
    ----------
    recording_path : str
        Path to the WAV file.
    stride_ms : float, optional
        Overlap stride used in milliseconds. The default is 5.0.
    window_ms : float, optional
        Window used in milliseconds. The default is 10.0.
    max_freq : float, optional
        Maximum frequency. The default is np.inf.
    min_freq : float, optional
        Minimum frequency. The default is 0.
    cut : tuple, optional
        Used for selecting a portion of the recording.
        Use a tuple (s_start, s_end) where s_start and s_end are 
        the beginning and the end of the section in seconds.

    Returns
    -------
    specgram : np.ndarray
        Spectrogram of the audio.
    freqs : np.ndarray
        Frequencies.
    times : np.ndarray
        Time axis.

    """
    
    import librosa

    # Load audio file
    samples, sample_rate = librosa.load(recording_path, sr=None, mono=True)
    
    # Compute spectrogram
    specgram = librosa.feature.melspectrogram(y=samples, sr=sample_rate, n_fft=int(sample_rate * window_ms / 1000),
                                              hop_length=int(sample_rate * stride_ms / 1000),
                                              fmax=max_freq, fmin=min_freq)
    specgram_db = librosa.power_to_db(specgram, ref=np.max)
    
    # Compute time axis (hop between frames is stride_ms, in seconds)
    times = np.arange(specgram.shape[1]) * (stride_ms / 1000.0)
    
    # Compute frequency axis
    freqs = librosa.core.mel_frequencies(n_mels=specgram.shape[0], fmin=min_freq, fmax=max_freq)
    
    # Apply cut if specified
    if cut is not None:
        s_start, s_end = cut
        start_frame = max(0, int(s_start * 1000.0 / stride_ms))
        end_frame = int(s_end * 1000.0 / stride_ms)
        specgram_db = specgram_db[:, start_frame:end_frame]
        times = times[start_frame:end_frame]
    
    return specgram_db, freqs, times

def plot_spectogram(specgram, freqs, times, ms=False, log=True, eps= 1e-14):
    """
    Plot the spectrogram.

    Parameters
    ----------
    specgram
    freqs
    times
    ms : Plot with the time in seconds. The default is False.
    log : The default is True.
    eps : The default is 1e-14.

    Returns
    -------
    ax

    """
    import matplotlib.pyplot as plt

    if ms :
        fig, ax = plt.subplots(figsize=(10, 5))
        if log :
            ax.pcolormesh(times, freqs, np.log(specgram + eps), shading='auto', cmap='viridis')
        else:
            ax.pcolormesh(times, freqs, specgram, shading='auto', cmap='viridis')
        plt.ylabel('Frequency [Hz]')
        plt.xlabel('Time [ms]')
        # plt.xticks(np.arange(0, times[-1]+0.1, step=0.1))
        plt.yticks(np.arange(freqs[0],freqs[-1], step=1000))
        plt.title('Spectrogram')
    else :
        fig, ax = plt.subplots(figsize=(10, 5))
        if log :
            ax.pcolormesh(np.arange(0, specgram.shape[1]), freqs, np.log(specgram + eps), shading='auto', cmap='viridis')
        else:
            ax.pcolormesh(np.arange(0, specgram.shape[1]), freqs, specgram, shading='auto', cmap='viridis')
        plt.ylabel('Frequency [Hz]')
        plt.xlabel('Time')
        # plt.xticks(np.arange(0, specgram.shape[1], step=50))
        plt.yticks(np.arange(freqs[0],freqs[-1], step=1000))
        plt.title('Spectrogram')

    return ax

def transform_file_name(file_name):
    # Utilisation d'une expression régulière pour extraire les parties nécessaires du nom de fichier
    match = re.match(r'Exp_(\d{2})_(\w{3})_(\d{4})_(\d{4})_channel_(\d)', file_name)
    if match:
        day = match.group(1)
        month = match.group(2)
        year = match.group(3)[2:]  # Récupération des deux derniers chiffres de l'année
        time = match.group(4)
        channel = match.group(5)
        transformed_name = f"{day}_{month}_{year}_{time}_c{channel}"
        return transformed_name
    else:
        return file_name.split('.')[0]

def prepare_csv_data(file_path, record_names, positive_initial, positive_finish):
    part = file_path.split('wav-')

    name = part[0] + "wav"
    record_names.append(name)
    
    ini = part[1].replace(".jpg", "")
    ini = float(ini)
    positive_initial.append(ini)
    
    fin = ini + 0.8
    fin = round(fin, 1)
    positive_finish.append(fin)
    
    return record_names, positive_initial, positive_finish

def save_csv(record_names, positive_initial, positive_finish, class_1_scores, csv_path):
    """Write detections to a predictions CSV (header only when there is no detection)."""
    df = pd.DataFrame({'file_name': record_names,
                       'initial_point': positive_initial,
                       'finish_point': positive_finish,
                       'confidence': class_1_scores})
    df.to_csv(csv_path, index=False)

def process_audio_file_old(file_path, saving_folder="./images", batch_size=50, start_time=0, end_time=None, save=False, wlen=2048,
                       nfft=2048, sliding_w=0.4, cut_low_frequency=3, cut_high_frequency=20, target_width_px=903,
                       target_height_px=677):
    """
    Process an audio file and generate spectrogram images.

    Parameters:
    - file_path (str): Path to the audio file.
    - saving_folder (str): Path to the folder where the spectrogram images will be saved. Default is "./images".
    - batch_size (int): Number of spectrogram images to generate. Default is 50.
    - start_time (float): Start time in seconds for processing the audio file. Default is 0.
    - end_time (float): End time in seconds for processing the audio file. Default is None.
    - save (bool): Whether to save the spectrogram images. Default is False.
    - wlen (int): Length of the window for spectrogram calculation. Default is 2048.
    - nfft (int): Number of points for FFT calculation. Default is 2048.
    - sliding_w (float): Sliding window size in seconds. Default is 0.4.
    - cut_low_frequency (int): Lower frequency limit for the spectrogram plot. Default is 3.
    - cut_high_frequency (int): Upper frequency limit for the spectrogram plot. Default is 20.
    - target_width_px (int): Width of the spectrogram image in pixels. Default is 903.
    - target_height_px (int): Height of the spectrogram image in pixels. Default is 677.

    Returns:
    - images (list): List of spectrogram images as numpy arrays.

    Raises:
    - FileNotFoundError: If the audio file is not found.
    """

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    try:
        # Load sound recording
        fs, x = wavfile.read(file_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"File {file_path} not found.")
    
    # Create the saving folder if it doesn't exist
    if save and not os.path.exists(saving_folder):
        os.makedirs(saving_folder)
    
    # Calculate the spectrogram parameters
    hop = round(0.8 * wlen)  # window hop size
    win = blackman(wlen, sym=False)

    images = []
    file_name = os.path.splitext(os.path.basename(file_path))[0]
    N = len(x)  # signal length

    if end_time is not None:
        N = min(N, int(end_time * fs))

    low = int(start_time * fs)
    
    samples_per_slice = int(sliding_w * fs)

    for _ in range(batch_size):
        if low + samples_per_slice > N:  # Check if the slice exceeds the signal length
            break
        x_w = x[low:low + samples_per_slice]
        
        # Calculate the spectrogram
        f, t, Sxx = spectrogram(x_w, fs, nperseg=wlen, noverlap=hop, nfft=nfft, window=win)
        Sxx = 20 * np.log10(np.abs(Sxx)+1e-14)  # Convert to dB

        # Create the spectrogram plot
        fig, ax = plt.subplots()
        ax.pcolormesh(t, f / 1000, Sxx, cmap='gray')
        ax.set_ylim(cut_low_frequency, cut_high_frequency)

        ax.set_axis_off()  # Turn off axis
        fig.set_size_inches(target_width_px / plt.rcParams['figure.dpi'], target_height_px / plt.rcParams['figure.dpi'])
        
        # Adjust margins
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
      
        # Save the spectrogram as a JPG image without borders
        if save:
            image_name = os.path.join(saving_folder, f"{file_name}-{low/fs}.jpg")
            fig.savefig(image_name, dpi=plt.rcParams['figure.dpi'])  # Save without borders

        fig.canvas.draw()
        image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        images.append(image)

        low += samples_per_slice

    plt.close('all')  # Close all figures to release memory

    return images



def load_audio(file_path):
    """
    Load a recording as a mono signal.

    WAV files are read with scipy (native integer samples), FLAC files with
    soundfile (falling back to librosa). Multi-channel recordings are reduced
    to their first channel.

    Returns:
        (fs, x): sampling rate in Hz and 1-D numpy array of samples.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File {file_path} not found.")

    if os.path.splitext(file_path)[1].lower() == '.flac':
        try:
            import soundfile as sf
        except ImportError:
            try:
                import librosa
            except ImportError as exc:
                raise ImportError("Please install soundfile or librosa to process FLAC files.") from exc
            x, fs = librosa.load(file_path, sr=None, mono=False)
            if x.ndim > 1:
                x = x[0]
            return int(fs), np.asarray(x, dtype=np.float32)
        x, fs = sf.read(file_path, dtype='float32', always_2d=False)
        if x.ndim > 1:
            x = x[:, 0]
        return int(fs), x
    else:
        fs, x = wavfile.read(file_path)
        if x.ndim > 1:
            x = x[:, 0]
    return fs, x


def prepare_audio(x, fs, settings=PAPER_SPECTROGRAM):
    """
    Put a loaded signal in the form the spectrogram code expects: mono, and
    with the paper settings float32 in [-1, 1], resampled to
    ``settings.target_fs`` when the rates differ.

    Returns:
        (fs, x)
    """
    x = np.asarray(x)
    if x.ndim > 1:
        x = x[:, 0]
    if not settings.float_audio:
        if np.issubdtype(x.dtype, np.floating):
            return int(fs), (x * 32768.0).astype(np.float32)
        return int(fs), x
    if np.issubdtype(x.dtype, np.integer):
        if x.dtype == np.uint8:  # 8-bit WAV files are unsigned
            x = (x.astype(np.float32) - 128.0) / 128.0
        else:
            x = x.astype(np.float32) / float(2 ** (8 * x.dtype.itemsize - 1))
    else:
        x = x.astype(np.float32)

    if settings.target_fs is not None and int(fs) != int(settings.target_fs):
        try:
            import librosa
        except ImportError as exc:
            raise ImportError(f"librosa is required to resample audio from {fs} Hz to "
                              f"{settings.target_fs} Hz.") from exc
        x = np.asarray(librosa.resample(x, orig_sr=int(fs), target_sr=int(settings.target_fs)), dtype=np.float32)
        fs = int(settings.target_fs)
    return int(fs), x


def spectrogram_image(samples, fs, settings=PAPER_SPECTROGRAM, size=(224, 224)):
    """
    Spectrogram image of one audio window, as fed to the detector.

    Log-power spectrogram, min-max normalised to 0-255 over the whole spectrum,
    cropped to the frequency band (low frequencies at the bottom) and resized
    with nearest-neighbour interpolation. With the paper settings this
    reproduces the images of the OpenWhistle-CNN dataset pixel for pixel.

    Args:
        samples: 1-D signal prepared by :func:`prepare_audio`.
        size: (width, height) of the image, used when ``settings.image_size`` is None.

    Returns:
        uint8 array of shape (height, width, 3).
    """
    import cv2

    f, _, sxx = spectrogram(samples, fs, nperseg=settings.wlen, noverlap=settings.noverlap, nfft=settings.nfft,
                            window=blackman(settings.wlen, sym=False), scaling='density', mode='psd')
    sxx = 10.0 * np.log10(np.abs(sxx) + 1e-19)
    value_range = np.max(sxx) - np.min(sxx)
    if settings.float_audio:
        sxx = (sxx - np.min(sxx)) / (value_range + 1e-12) * 255.0  # formula of the official code
    elif value_range > 0:
        sxx = (sxx - np.min(sxx)) / value_range * 255.0
    else:
        sxx = np.zeros_like(sxx)

    low_idx = np.searchsorted(f, settings.cut_low_frequency * 1000)
    high_idx = np.searchsorted(f, settings.cut_high_frequency * 1000)
    if high_idx <= low_idx:
        raise ValueError(
            f"Frequency band {settings.cut_low_frequency}-{settings.cut_high_frequency} kHz "
            f"contains no FFT bins at {fs} Hz (Nyquist {fs / 2000:.2f} kHz)."
        )
    gray = np.clip(np.flipud(sxx[low_idx:high_idx, :]), 0, 255).astype(np.uint8)

    width, height = settings.image_size or size
    resized = cv2.resize(gray, (int(width), int(height)), interpolation=cv2.INTER_NEAREST)
    return np.stack([resized, resized, resized], axis=2)


def window_starts(n_samples, fs, settings=PAPER_SPECTROGRAM, start_time=0.0, end_time=None):
    """
    Start sample of every complete window between ``start_time`` and ``end_time`` (seconds).

    Returns:
        (starts, samples_per_window): 1-D integer array and the window length in samples.
    """
    if start_time < 0:
        raise ValueError("start_time must be non-negative.")
    samples_per_window = round(settings.window_duration * fs)
    hop = round(settings.window_hop * fs)
    first = round(start_time * fs)
    last = n_samples if end_time is None else min(n_samples, round(end_time * fs))
    if last - first < samples_per_window:
        return np.array([], dtype=np.int64), samples_per_window
    count = 1 + (last - first - samples_per_window) // hop
    return first + hop * np.arange(count, dtype=np.int64), samples_per_window


def audio_to_spectrogram_images(x, fs, file_name="audio", saving_folder="./images", batch_size=50,
                                start_time=0, end_time=3, save=False, wlen=2048, nfft=2048,
                                sliding_w=WINDOW_HOP, cut_low_frequency=3, cut_high_frequency=20,
                                target_width_px=1167, target_height_px=875,
                                window_duration=None, stft_overlap=None):
    """
    Turn an already loaded signal into spectrogram images.

    Each image covers ``window_duration`` seconds of audio (default
    ``WINDOW_DURATION``); consecutive images start ``sliding_w`` seconds apart.
    ``stft_overlap`` is the fraction of the FFT window shared by consecutive
    FFT frames (default ``STFT_OVERLAP``). See :func:`process_audio_file` for
    the other parameters.
    """
    import cv2

    if window_duration is None:
        window_duration = WINDOW_DURATION
    if stft_overlap is None:
        stft_overlap = STFT_OVERLAP
    win = blackman(wlen, sym=False)
    noverlap = wlen - round((1 - stft_overlap) * wlen)  # samples shared by consecutive FFT frames

    if save:
        os.makedirs(saving_folder, exist_ok=True)

    images = []
    N = len(x)
    if end_time is not None:
        N = min(N, int(end_time * fs))
    low = int(start_time * fs)
    new_samples_per_slice = int(sliding_w * fs)
    samples_per_slice = int(window_duration * fs)

    low_idx = high_idx = None
    for _ in range(batch_size):
        if low + samples_per_slice > N:
            break

        x_w = x[low:low + samples_per_slice]
        f, t, Sxx = spectrogram(x_w, fs, nperseg=wlen, noverlap=noverlap, nfft=nfft, window=win, scaling='density', mode='psd')
        # Convert to dB scale
        Sxx = 10 * np.log10(np.abs(Sxx) + 1e-19)
        # Normalize Sxx to 0-255 (a perfectly flat slice, e.g. digital silence, maps to black)
        value_range = np.max(Sxx) - np.min(Sxx)
        if value_range > 0:
            Sxx = (Sxx - np.min(Sxx)) / value_range * 255
        else:
            Sxx = np.zeros_like(Sxx)

        if low_idx is None:
            # f is in Hz; the limits are given in kHz
            low_idx = np.searchsorted(f, cut_low_frequency * 1000)
            high_idx = np.searchsorted(f, cut_high_frequency * 1000)

        # Crop the frequency axis and put low frequencies at the bottom of the image
        Sxx_cropped = np.flipud(Sxx[low_idx:high_idx, :])
        img_gray = np.clip(Sxx_cropped, 0, 255).astype(np.uint8)

        resized = cv2.resize(img_gray, (target_width_px, target_height_px), interpolation=cv2.INTER_NEAREST)
        # Convert to 3-channel image by stacking the grayscale image three times
        image = np.stack([resized, resized, resized], axis=2)

        if save:
            image_name = os.path.join(saving_folder, f"{file_name}-{low/fs:.2f}_fast.jpg")
            cv2.imwrite(image_name, image)

        images.append(image)
        low += new_samples_per_slice

    return images


def process_audio_file(file_path, saving_folder="./images", batch_size=50, start_time=0, end_time=3, 
                       save=False, wlen=2048, nfft=2048, sliding_w=WINDOW_HOP, cut_low_frequency=3, 
                       cut_high_frequency=20, target_width_px=1167, target_height_px=875):
    """
    Process an audio file and generate spectrogram images.

    The spectrogram (in dB) is converted directly to a grayscale image: the
    frequency range is cropped, values are normalized to 0-255 and the result
    is resized with OpenCV (no matplotlib figure involved).

    This reads the whole file on every call. To process a long recording in
    several batches, load it once with :func:`load_audio` and call
    :func:`audio_to_spectrogram_images` instead.

    Parameters:
        file_path (str): Path to the audio file (.wav or .flac).
        saving_folder (str): Folder to save images (if save=True).
        batch_size (int): Maximum number of spectrogram images to generate.
        start_time (float): Start time in seconds.
        end_time (float): End time in seconds (None for the end of the file).
        save (bool): Whether to save the images.
        wlen (int): Window length for spectrogram calculation.
        nfft (int): Number of FFT points.
        sliding_w (float): Hop between two consecutive images, in seconds.
        cut_low_frequency (int): Lower frequency limit (in kHz) for the spectrogram.
        cut_high_frequency (int): Upper frequency limit (in kHz) for the spectrogram.
        target_width_px (int): Target image width in pixels.
        target_height_px (int): Target image height in pixels.

    Returns:
        images (list): List of spectrogram images as numpy arrays (H, W, 3), uint8.
        
    Raises:
        FileNotFoundError: If the audio file is not found.
    """
    fs, x = load_audio(file_path)
    file_name = os.path.splitext(os.path.basename(file_path))[0]
    return audio_to_spectrogram_images(
        x, fs, file_name=file_name, saving_folder=saving_folder, batch_size=batch_size,
        start_time=start_time, end_time=end_time, save=save, wlen=wlen, nfft=nfft,
        sliding_w=sliding_w, cut_low_frequency=cut_low_frequency,
        cut_high_frequency=cut_high_frequency, target_width_px=target_width_px,
        target_height_px=target_height_px)
