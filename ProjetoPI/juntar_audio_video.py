import subprocess
from pathlib import Path

def juntar_audio_video(video_path: str, audio_path: str, output_path: str = None):
    """
    Junta um ficheiro de vídeo (.mp4) sem som com um ficheiro de áudio (.mp3)
    usando FFmpeg.

    Args:
        video_path (str): Caminho para o vídeo (.mp4)
        audio_path (str): Caminho para o áudio (.mp3)
        output_path (str, opcional): Caminho de saída (.mp4)
    """
    video = Path(video_path)
    audio = Path(audio_path)

    if output_path is None:
        output_path = str(video.with_name(video.stem + "_com_audio.mp4"))

    # Comando FFmpeg:
    # -i vídeo  -i áudio  -> inputs
    # -c:v copy -> copia o vídeo sem recomprimir
    # -c:a aac  -> converte o áudio para AAC (compatível com MP4)
    # -shortest -> pára quando o mais curto (vídeo ou áudio) termina
    cmd = [
        "ffmpeg",
        "-y",  # sobrescreve se já existir
        "-i", str(video),
        "-i", str(audio),
        "-c:v", "copy",
        "-c:a", "aac",
        "-shortest",
        str(output_path)
    ]

    print(f"🔧 A juntar áudio e vídeo...")
    subprocess.run(cmd, check=True)
    print(f"✅ Ficheiro criado: {output_path}")

if __name__ == "__main__":
    # Exemplo de uso
    juntar_audio_video("video_sem_som.mp4", "audio.mp3")
