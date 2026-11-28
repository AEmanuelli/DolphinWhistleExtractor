import os
from tqdm import tqdm


def vidéoetaudio(intervalles, fichier_video, fichier_audio, dossier_sortie_video):
    """Extract synchronized video+audio segments for ``intervalles``."""
    from moviepy.editor import VideoFileClip, AudioFileClip

    video = VideoFileClip(fichier_video)
    audio = AudioFileClip(fichier_audio)
    try:
        max_duration = min(
            d for d in (video.duration, audio.duration) if d is not None
        ) if (video.duration is not None or audio.duration is not None) else None

        with tqdm(total=len(intervalles), desc=f'Extraction for {fichier_video}') as pbar:
            for debut, fin in intervalles:
                start = max(0.0, float(debut))
                stop = min(float(max_duration), float(fin)) if max_duration is not None else float(fin)
                if stop > start:
                    nom_sortie = f'extrait_{debut}_{fin}.mp4'
                    chemin_sortie = os.path.join(dossier_sortie_video, nom_sortie)
                    if not os.path.exists(chemin_sortie):
                        extrait_video = video.subclip(start, stop)
                        extrait_audio = audio.subclip(start, stop)
                        extrait_video = extrait_video.set_audio(extrait_audio)
                        extrait_video.write_videofile(
                            chemin_sortie, codec='libx264', audio_codec='aac', fps=video.fps, verbose=False
                        )
                pbar.update(1)
    finally:
        video.close()
        audio.close()