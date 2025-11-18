#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Transcreve o áudio de um vídeo e gera:
 - transcrição em texto simples (.txt)
 - legendas SRT (.srt)
 - legendas WebVTT (.vtt)
 - metadata completa em JSON (.json) com timestamps por segmento e por palavra

Requisitos:
  - Python 3.9+
  - ffmpeg instalado (ffmpeg na PATH)
  - pip install faster-whisper soundfile tqdm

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
from typing import List, Dict, Any, Optional

from tqdm import tqdm
from faster_whisper import WhisperModel


def secs_to_srt(ts: float) -> str:
    if ts is None or math.isnan(ts):
        ts = 0.0
    ms = int(round(ts * 1000))
    hours = ms // 3_600_000
    ms %= 3_600_000
    minutes = ms // 60_000
    ms %= 60_000
    seconds = ms // 1000
    ms %= 1000
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{ms:03d}"


def secs_to_vtt(ts: float) -> str:
    if ts is None or math.isnan(ts):
        ts = 0.0
    ms = int(round(ts * 1000))
    hours = ms // 3_600_000
    ms %= 3_600_000
    minutes = ms // 60_000
    ms %= 60_000
    seconds = ms // 1000
    ms %= 1000
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{ms:03d}"


def detect_compute_type(model_size: str) -> str:
    if model_size in {"large-v3", "large"}:
        return "int8_float16"
    return "int8"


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
    """Transcreve escrevendo ficheiros em streaming (baixa memória)."""
    if compute_type is None:
        compute_type = detect_compute_type(model_size)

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

    # obter gerador de segmentos e info (info tem language e duration)
    segments, info = model.transcribe(str(input_path), **transcribe_kwargs)

    # preparar paths de saída
    out_dir = (out_dir or input_path.parent).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base = input_path.stem
    out_json = out_dir / f"{base}.transcricao.json"
    out_srt = out_dir / f"{base}.srt"
    out_vtt = out_dir / f"{base}.vtt"
    out_txt = out_dir / f"{base}.txt"

    print(f"\n[INFO] A escrever na pasta: {out_dir}\n", flush=True)
    print("\n🔊 Iniciando transcrição...\n", flush=True)

    # abrir escritores em streaming
    total_segments = 0
    first_txt = True
    json_first_segment = True
    srt_index = 0

    try:
        with \
            out_srt.open("w", encoding="utf-8", newline="\n") as fsrt, \
            out_vtt.open("w", encoding="utf-8", newline="\n") as fvtt, \
            out_txt.open("w", encoding="utf-8", newline="\n") as ftxt, \
            out_json.open("w", encoding="utf-8", newline="\n") as fjson:

            # cabeçalho VTT
            fvtt.write("WEBVTT\n\n")

            # cabeçalho JSON (streaming válido)
            lang_used = getattr(info, "language", None) if hasattr(info, "language") else language
            duration_sec = getattr(info, "duration", None)
            header = {
                "language": lang_used,
                "duration_sec": duration_sec,
                "model_size": model_size,
                "compute_type": compute_type,
                "beam_size": beam_size,
                "vad_filter": vad_filter,
                "language_forced": language is not None,
                "segments": []  # vamos escrever manualmente a lista abaixo
            }
            # escrevemos o início do objeto e da lista "segments"
            fjson.write("{\n")
            fjson.write(f'  "language": {json.dumps(lang_used)},\n')
            fjson.write(f'  "duration_sec": {json.dumps(duration_sec)},\n')
            fjson.write(f'  "model_size": {json.dumps(model_size)},\n')
            fjson.write(f'  "compute_type": {json.dumps(compute_type)},\n')
            fjson.write(f'  "beam_size": {json.dumps(beam_size)},\n')
            fjson.write(f'  "vad_filter": {json.dumps(vad_filter)},\n')
            fjson.write(f'  "language_forced": {json.dumps(language is not None)},\n')
            fjson.write('  "segments": [\n')

            # iterar segmentos e escrever tudo em streaming
            for seg in tqdm(segments, desc="🪶 Transcrevendo", unit="segmento"):
                total_segments += 1
                srt_index += 1

                seg_dict = {
                    "id": seg.id,
                    "start": float(seg.start or 0.0),
                    "end": float(seg.end or 0.0),
                    "text": seg.text or "",
                    "avg_logprob": getattr(seg, "avg_logprob", None),
                    "no_speech_prob": getattr(seg, "no_speech_prob", None),
                    "compression_ratio": getattr(seg, "compression_ratio", None),
                    "words": [],
                }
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

                # SRT
                fsrt.write(
                    f"{srt_index}\n"
                    f"{secs_to_srt(seg_dict['start'])} --> {secs_to_srt(seg_dict['end'])}\n"
                    f"{seg_dict['text'].strip()}\n\n"
                )

                # VTT
                fvtt.write(
                    f"{secs_to_vtt(seg_dict['start'])} --> {secs_to_vtt(seg_dict['end'])}\n"
                    f"{seg_dict['text'].strip()}\n\n"
                )

                # TXT (contínuo)
                t = seg_dict["text"].strip()
                if t:
                    if not first_txt:
                        ftxt.write(" ")
                    ftxt.write(t)
                    first_txt = False

                # JSON (lista em streaming, vírgulas corretas)
                if not json_first_segment:
                    fjson.write(",\n")
                else:
                    json_first_segment = False
                fjson.write("    " + json.dumps(seg_dict, ensure_ascii=False))

                # flush periódico
                if (total_segments % max(1, stream_flush_every)) == 0:
                    fsrt.flush(); fvtt.flush(); ftxt.flush(); fjson.flush()
                    os.fsync(fsrt.fileno()); os.fsync(fvtt.fileno()); os.fsync(ftxt.fileno()); os.fsync(fjson.fileno())

            # finalizar TXT com newline
            ftxt.write("\n")

            # fechar JSON corretamente
            fjson.write("\n  ]\n")
            fjson.write("}\n")

            # flush final
            fsrt.flush(); fvtt.flush(); ftxt.flush(); fjson.flush()
            os.fsync(fsrt.fileno()); os.fsync(fvtt.fileno()); os.fsync(ftxt.fileno()); os.fsync(fjson.fileno())

    except Exception as e:
        print("\n[ERRO] Falha na escrita dos ficheiros:", e, file=sys.stderr)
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
            "txt": str(out_txt),
            "srt": str(out_srt),
            "vtt": str(out_vtt),
            "json": str(out_json),
        }
    }


def main():
    parser = argparse.ArgumentParser(description="Transcrever vídeo com timestamps e gerar legendas.")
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
    print("Ficheiros gerados (paths absolutos):")
    for k, v in result["out_paths"].items():
        print(f" - {k.upper()}: {Path(v).resolve()}")
    print()


if __name__ == "__main__":
    main()
