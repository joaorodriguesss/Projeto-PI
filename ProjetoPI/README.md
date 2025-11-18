============================================================
           TRANSCRIÇÃO DE ÁUDIO A PARTIR DE VÍDEO
============================================================

Este projeto contém um script Python que extrai e transcreve
automáticamente o áudio presente num ficheiro de vídeo,
utilizando o modelo Whisper (via biblioteca "faster-whisper").

O programa produz:
 - Um ficheiro de texto com a transcrição completa (.txt)
 - Ficheiros de legendas (.srt e .vtt)
 - Um ficheiro JSON com metadados detalhados (timestamps,
   língua detetada, confiança e palavras com tempo exato)

Ideal para criar legendas, analisar entrevistas ou gerar
transcrições automáticas de vídeos e apresentações.

------------------------------------------------------------
REQUISITOS
------------------------------------------------------------
- Python 3.9 ou superior
- FFmpeg instalado no sistema
- Dependências do ficheiro requirements.txt

------------------------------------------------------------
INSTALAÇÃO
------------------------------------------------------------

1) Instalar o FFmpeg:

   macOS:
       brew install ffmpeg

   Ubuntu / Debian:
       sudo apt update && sudo apt install -y ffmpeg

   Windows (PowerShell com Chocolatey):
       choco install ffmpeg

   Verificar instalação:
       ffmpeg -version

2) Criar e ativar um ambiente virtual (venv):

   macOS / Linux:
       python3 -m venv .venv
       source .venv/bin/activate

   Windows:
       python -m venv .venv
       .venv\Scripts\activate

3) Instalar as dependências:

       pip install --upgrade pip
       pip install -r requirements.txt

------------------------------------------------------------
UTILIZAÇÃO
------------------------------------------------------------

Executar o script principal:

   python transcrever_video.py caminho/para/video.mp4

O script irá:
 - Detetar automaticamente a língua falada
 - Transcrever o áudio
 - Gerar os seguintes ficheiros:
       video.txt
       video.srt
       video.vtt
       video.transcricao.json

------------------------------------------------------------
OPÇÕES MAIS COMUNS
------------------------------------------------------------

--model         Tamanho do modelo Whisper (tiny, base, small, medium, large-v3)
--language      Forçar uma língua específica (ex.: pt, en, es)
--device        Dispositivo de computação (auto, cpu, cuda)
--compute-type  Precisão numérica (float16, int8, int8_float16, etc.)
--beam-size     Beam size para decodificação (default: 5)
--no-vad        Desativa o filtro de voz (VAD)
--chunk-ms      Define o tamanho dos blocos em milissegundos (para vídeos longos)

Exemplo:
   python transcrever_video.py video.mp4 --model medium --language pt --device auto

------------------------------------------------------------
FICHEIROS GERADOS
------------------------------------------------------------

video.txt              -> Transcrição completa em texto
video.srt              -> Legendas estilo filme
video.vtt              -> Legendas WebVTT (para web)
video.transcricao.json -> Metadados detalhados (segmentos e palavras)

Exemplo de estrutura JSON:
{
  "language": "pt",
  "duration_sec": 123.45,
  "segments": [
    {
      "start": 0.0,
      "end": 5.2,
      "text": "Olá a todos, bem-vindos à apresentação.",
      "words": [
        {"word": "Olá", "start": 0.0, "end": 0.4},
        {"word": "a", "start": 0.4, "end": 0.5},
        {"word": "todos,", "start": 0.5, "end": 1.0}
      ]
    }
  ]
}

------------------------------------------------------------
DICAS
------------------------------------------------------------

- Em computadores sem GPU, o modo por omissão usa INT8 (otimizado para CPU).
- Se tiveres uma GPU, usa:
      --device cuda
  e um modelo maior (ex.: --model medium).
- Mantém o VAD ativo para evitar ruído ou pausas excessivas.
- Se souberes a língua do vídeo, define-a com --language pt (melhor desempenho).
- Para vídeos longos, usa:
      --chunk-ms 60000
  para processar em blocos de 1 minuto.

------------------------------------------------------------
COMANDO ÚNICO (tudo de uma vez)
------------------------------------------------------------

macOS / Linux:
   python3 -m venv .venv && source .venv/bin/activate && \
   pip install -r requirements.txt && \
   python transcrever_video.py video.mp4 --language pt

Windows:
   python -m venv .venv && .venv\Scripts\activate && \
   pip install -r requirements.txt && \
   python transcrever_video.py video.mp4 --language pt

------------------------------------------------------------
LICENÇA
------------------------------------------------------------
Este projeto é distribuído sob a licença MIT.
Baseado na biblioteca open-source "faster-whisper".
============================================================
