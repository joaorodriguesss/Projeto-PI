#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Transcreve o áudio de um vídeo e gera apenas:
 - metadata completa em JSON (.json) com:
    • língua, duração, info de modelo
    • segmentos com timestamps, palavras
    • intensidade de áudio por segmento (RMS em dBFS)
    • resumo global de intensidade

Requisitos:
  - Python 3.9+
  - ffmpeg instalado (ffmpeg na PATH)
  - pip install faster-whisper soundfile numpy tqdm

Exemplos:
  python transcrever_video.py video.mp4 --model medium --language pt --compute-type int8
"""

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import soundfile as sf
from tqdm import tqdm
from faster_whisper import WhisperModel


import subprocess
import tempfile


def detect_compute_type(model_size: str) -> str:
    if model_size in {"large-v3", "large"}:
        return "int8_float16"
    return "int8"


def _safe_dbfs(rms: float, eps: float = 1e-12) -> float:
    """Converte RMS (0..1) para dBFS. 0 dBFS = sinal a 1.0; valores típicos são negativos."""
    return 20.0 * math.log10(max(rms, eps))

def _load_audio_mono(path: Path) -> Tuple[np.ndarray, int]:
    """
    Extrai o áudio de um ficheiro (vídeo ou mp3/mp4/etc) usando ffmpeg
    e devolve numpy array mono em float32 [-1, 1].
    Funciona em todos os formatos suportados por ffmpeg.
    """
    tmp_wav = Path(tempfile.gettempdir()) / f"tmp_audio_{os.getpid()}.wav"

    # comando ffmpeg silencioso
    cmd = [
        "ffmpeg", "-y",
        "-i", str(path),
        "-ac", "1",        # 1 canal (mono)
        "-ar", "16000",    # 16 kHz é suficiente para intensidade
        "-f", "wav",
        str(tmp_wav)
    ]

    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
        data = data[:, 0]  # já vem mono
        np.clip(data, -1.0, 1.0, out=data)
        return data, sr
    finally:
        # limpa o temporário
        if tmp_wav.exists():
            try:
                tmp_wav.unlink()
            except Exception:
                pass


def _segment_rms_dbfs(audio: np.ndarray, sr: int, start_s: float, end_s: float) -> Dict[str, float]:
    """Calcula RMS e pico (ambos em dBFS) do segmento [start_s, end_s]."""
    s = max(0, int(round(start_s * sr)))
    e = max(s, int(round(end_s * sr)))
    if e > len(audio):
        e = len(audio)
    if e <= s:
        return {"rms_dbfs": float("-inf"), "peak_dbfs": float("-inf")}
    seg = audio[s:e]

    # RMS
    rms = float(np.sqrt(np.mean(seg * seg)))
    rms_dbfs = _safe_dbfs(rms)

    # Pico absoluto
    peak = float(np.max(np.abs(seg)))
    peak_dbfs = _safe_dbfs(peak)

    return {"rms_dbfs": rms_dbfs, "peak_dbfs": peak_dbfs}


def _intensity_summary_dbfs(values: List[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"rms_dbfs_mean": None, "rms_dbfs_p95": None, "rms_dbfs_max": None}
    arr = np.array(values, dtype=np.float32)
    return {
        "rms_dbfs_mean": float(np.mean(arr)),
        "rms_dbfs_p95": float(np.percentile(arr, 95)),
        "rms_dbfs_max": float(np.max(arr)),
    }


def transcribe_video(
    input_path: Path,
    model_size: str = "small",
    language: Optional[str] = None,
    beam_size: int = 5,
    vad_filter: bool = True,
    compute_type: Optional[str] = None,
    device: Optional[str] = None,
    chunking_ms: Optional[int] = None,
    out_dir: Optional[Path] = None,
    stream_flush_every: int = 100,
) -> Dict[str, Any]:
    """Transcreve e escreve apenas JSON em streaming (baixa memória)."""
    if compute_type is None:
        compute_type = detect_compute_type(model_size)

    # Carregar áudio completo (para calcular intensidade por segmento)
    try:
        audio_mono, sr = _load_audio_mono(input_path)
    except Exception as e:
        print("\n[ERRO] Falha a carregar áudio para intensidade:", e, file=sys.stderr)
        traceback.print_exc()
        # fallback: áudio vazio
        audio_mono, sr = np.zeros(1, dtype=np.float32), 16000

    model = WhisperModel(
        model_size,
        device=device or "auto",
        compute_type=compute_type,
    )

    transcribe_kwargs = dict(
        language=language,
        beam_size=beam_size,
        vad_filter=vad_filter,
        word_timestamps=True,
    )
    if chunking_ms:
        transcribe_kwargs["chunk_length"] = max(5, math.ceil(chunking_ms / 1000))

    segments, info = model.transcribe(str(input_path), **transcribe_kwargs)

    # saída JSON
    out_dir = (out_dir or input_path.parent).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base = input_path.stem
    out_json = out_dir / f"{base}.transcricao.json"

    print(f"\n[INFO] A escrever na pasta: {out_dir}\n", flush=True)
    print("🔊 Iniciando transcrição (output: JSON único)...\n", flush=True)

    total_segments = 0
    json_first_segment = True
    rms_list: List[float] = []

    lang_used = getattr(info, "language", None) if hasattr(info, "language") else language
    duration_sec = getattr(info, "duration", None)

    try:
        with out_json.open("w", encoding="utf-8", newline="\n") as fjson:
            # Cabeçalho do JSON (streaming válido)
            fjson.write("{\n")
            fjson.write(f'  "language": {json.dumps(lang_used)},\n')
            fjson.write(f'  "duration_sec": {json.dumps(duration_sec)},\n')
            fjson.write(f'  "audio_sample_rate": {json.dumps(sr)},\n')
            fjson.write(f'  "model_size": {json.dumps(model_size)},\n')
            fjson.write(f'  "compute_type": {json.dumps(compute_type)},\n')
            fjson.write(f'  "beam_size": {json.dumps(beam_size)},\n')
            fjson.write(f'  "vad_filter": {json.dumps(vad_filter)},\n')
            fjson.write(f'  "language_forced": {json.dumps(language is not None)},\n')
            fjson.write('  "segments": [\n')

            for seg in tqdm(segments, desc="🪶 Transcrevendo", unit="segmento"):
                total_segments += 1

                seg_dict: Dict[str, Any] = {
                    "id": seg.id,
                    "start": float(seg.start or 0.0),
                    "end": float(seg.end or 0.0),
                    "text": seg.text or "",
                    "avg_logprob": getattr(seg, "avg_logprob", None),
                    "no_speech_prob": getattr(seg, "no_speech_prob", None),
                    "compression_ratio": getattr(seg, "compression_ratio", None),
                    "words": [],
                }
                # palavras
                if seg.words:
                    for w in seg.words:
                        seg_dict["words"].append(
                            {
                                "start": float(w.start or 0.0),
                                "end": float(w.end or 0.0),
                                "word": w.word,
                                "prob": getattr(w, "probability", None),
                            }
                        )

                # intensidade áudio (dBFS) para este segmento
                inten = _segment_rms_dbfs(audio_mono, sr, seg_dict["start"], seg_dict["end"])
                seg_dict.update(inten)
                if math.isfinite(inten["rms_dbfs"]):
                    rms_list.append(float(inten["rms_dbfs"]))

                # escrever item da lista
                if not json_first_segment:
                    fjson.write(",\n")
                else:
                    json_first_segment = False
                fjson.write("    " + json.dumps(seg_dict, ensure_ascii=False))

                # flush periódico
                if (total_segments % max(1, stream_flush_every)) == 0:
                    fjson.flush()
                    os.fsync(fjson.fileno())

            # fechar lista de segmentos
            fjson.write("\n  ],\n")

            # resumo de intensidade global
            summary = _intensity_summary_dbfs(rms_list)
            fjson.write('  "intensity_summary": ' + json.dumps(summary) + "\n")
            fjson.write("}\n")

            # flush final
            fjson.flush()
            os.fsync(fjson.fileno())

    except Exception as e:
        print("\n[ERRO] Falha na escrita do ficheiro JSON:", e, file=sys.stderr)
        traceback.print_exc()
        raise

    print(f"\n✅ Transcrição concluída. {total_segments} segmentos processados.\n", flush=True)

    return {
        "language": lang_used,
        "duration_sec": duration_sec,
        "segments": None,  # evitamos devolver a lista gigante
        "model_size": model_size,
        "compute_type": compute_type,
        "beam_size": beam_size,
        "vad_filter": vad_filter,
        "language_forced": language is not None,
        "out_paths": {
            "json": str(out_json),
        }
    }


def main():
    parser = argparse.ArgumentParser(description="Transcrever vídeo e gerar apenas JSON (com intensidade por segmento).")
    parser.add_argument("input", type=str, help="Caminho para o ficheiro de vídeo (ex.: video.mp4)")
    parser.add_argument("--model", type=str, default="small",
                        help="Tamanho do modelo Whisper (tiny, base, small, medium, large-v3). Default: small")
    parser.add_argument("--language", type=str, default=None,
                        help="Código de língua ISO (ex.: pt, en). Por omissão autodetecta.")
    parser.add_argument("--beam-size", type=int, default=5, help="Beam size para decodificação (default: 5)")
    parser.add_argument("--no-vad", action="store_true", help="Desativa VAD (detetor de atividade de voz)")
    parser.add_argument("--compute-type", type=str, default=None,
                        help="Ex.: float16, int8, int8_float16, int8_float32. Default auto por modelo.")
    parser.add_argument("--device", type=str, default=None,
                        help="auto, cpu, cuda, cuda:0, etc. Default: auto")
    parser.add_argument("--chunk-ms", type=int, default=None,
                        help="Comprimento dos blocos em ms (opcional, útil para máquinas com pouca RAM)")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="Pasta de saída (por omissão, a mesma do ficheiro de entrada)")
    parser.add_argument("--stream", type=int, default=100,
                        help="Flush de escrita a cada N segmentos (default: 100)")

    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Ficheiro não encontrado: {in_path}")

    vad_filter = not args.no_vad
    out_dir = Path(args.out_dir).resolve() if args.out_dir else None

    result = transcribe_video(
        input_path=in_path,
        model_size=args.model,
        language=args.language,
        beam_size=args.beam_size,
        vad_filter=vad_filter,
        compute_type=args.compute_type,
        device=args.device,
        chunking_ms=args.chunk_ms,
        out_dir=out_dir,
        stream_flush_every=args.stream,
    )

    print("\n=== Transcrição concluída ===")
    print(f"Língua: {result['language']}")
    if result.get("duration_sec") is not None:
        print(f"Duração (s): {result['duration_sec']:.2f}")
    print("Ficheiro gerado (path absoluto):")
    print(f" - JSON: {Path(result['out_paths']['json']).resolve()}\n")


if __name__ == "__main__":
    main()
