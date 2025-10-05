import torch
from pydub import AudioSegment
import re
import os
import tempfile
import gradio as gr
from datetime import datetime
from enum import Enum
from ukrainian_tts.tts import TTS, Stress, Voices
from torch.cuda import is_available
from os import getenv
from threading import Thread
from queue import Queue
from time import sleep


# --- ФУНКЦІЇ ЛОГУВАННЯ (ЗБЕРІГАЄМО ЯК Є, ЩОБ НЕ ЛАМАТИ КОД) ---

# if getenv("HF_API_TOKEN") is not None:
#     log_queue = Queue()
#     t = Thread(target=check_thread, args=(log_queue,))
#     t.start()


class VoiceOption(Enum):
    Tetiana = "Тетяна (жіночий) 👩"
    Mykyta = "Микита (чоловічий) 👨"
    Lada = "Лада (жіночий) 👩"
    Dmytro = "Дмитро (чоловічий) 👨"
    Oleksa = "Олекса (чоловічий) 👨"


print(f"CUDA available? {is_available()}")

# !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
# ПЕРЕВІРТЕ: Я залишаю "cuda" згідно з вашим попереднім запитом.
# !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
ukr_tts = TTS(device="cuda")


# --- ДОПОМІЖНІ ФУНКЦІЇ ДЛЯ ПАРСИНГУ SRT (використовуємо лише для видобутку тексту) ---
def time_to_ms(time_str):
    """Конвертує рядок часу SRT (HH:MM:SS,ms) у мілісекунди."""
    try:
        h, m, s_ms = time_str.split(':')
        s, ms = s_ms.split(',')
        return (int(h) * 3600 + int(m) * 60 + int(s)) * 1000 + int(ms)
    except ValueError:
        return 0

def parse_srt_with_timing(content: str):
    """Парсить вміст SRT, повертаючи список (текст, тривалість_у_мілісекундах) - останнє тут ігнорується."""
    content = re.sub(r'<[^>]+>', '', content)
    
    # Регулярний вираз для пошуку блоків SRT
    pattern = re.compile(r'(\d+)\n(\d{2}:\d{2}:\d{2},\d{3}) --> (\d{2}:\d{2}:\d{2},\d{3})\n(.+?)(?=\n\n|\Z)', re.DOTALL)
    segments_with_time = []
    
    for match in pattern.finditer(content):
        text = match.group(4).strip().replace('\n', ' ')
        if text:
            segments_with_time.append((text, 0)) # Тривалість ігноруємо
            
    return segments_with_time

# --- ОНОВЛЕНА ФУНКЦІЯ СИНТЕЗУ З ФІНАЛЬНОЮ КОРЕКЦІЄЮ ШВИДКОСТІ ---
# Додаємо новий аргумент target_duration_str
def tts(text: str, file_input, voice: str, target_duration_str: str):
    print("============================")
    print("Original text:", text)
    print("File input:", file_input) 
    print("Voice", voice)
    print("Target Duration String:", target_duration_str)
    print("Time:", datetime.utcnow())

    voice_mapping = {
        VoiceOption.Tetiana.value: Voices.Tetiana.value,
        VoiceOption.Mykyta.value: Voices.Mykyta.value,
        VoiceOption.Lada.value: Voices.Lada.value,
        VoiceOption.Dmytro.value: Voices.Dmytro.value,
        VoiceOption.Oleksa.value: Voices.Oleksa.value,
    }
    speaker_name = voice_mapping[voice]

    # ІНІЦІАЛІЗАЦІЯ
    text_to_synthesize = text.strip() 
    segments_to_process = [] 
    
    # --- ОБРОБКА ФАЙЛУ (SRT або TXT) ---
    if file_input is not None:
        file_extension = os.path.splitext(file_input.name)[1].lower()
        try:
            with open(file_input.name, 'r', encoding='utf-8') as f:
                content = f.read()
            
            if not content.strip():
                return None, "Завантажений файл порожній."
            
            if file_extension == '.srt':
                # Парсинг SRT (витягуємо лише текст)
                segments_with_time = parse_srt_with_timing(content)
                if not segments_with_time:
                    return None, "SRT файл не містить тексту."
                
                # Об'єднуємо весь текст для подальшої OOM-сегментації
                text_to_synthesize = " ".join([text for text, _ in segments_with_time])
                print(f"SRT file parsed. Total text length: {len(text_to_synthesize)} chars.")

            else: # Якщо це .txt
                text_to_synthesize = content
                print("Using content from uploaded TXT file.")
                
        except Exception as e:
            return None, f"Помилка при читанні файлу: {e}"
    
    if not text_to_synthesize:
        return None, "Будь ласка, введіть текст або завантажте файл."
        
    # --- СЕГМЕНТАЦІЯ ДЛЯ УНИКНЕННЯ OOM ---
    if text_to_synthesize:
        # Використовуємо ліміт 2000 символів, як було в останньому файлі
        SEGMENT_LIMIT = 2000 
        
        segments = re.split(r'([.!?\n])', text_to_synthesize)
        current_segment = ""
        
        for item in segments:
            # item.strip() додано, щоб уникнути помилок при обробці лише розділових знаків, але ми залишаємо як є
            if len(current_segment) + len(item) < SEGMENT_LIMIT:
                current_segment += item
            else:
                if current_segment:
                    segments_to_process.append(current_segment)
                current_segment = item
                
        if current_segment:
            segments_to_process.append(current_segment)
            
    if not segments_to_process:
        return None, "Будь ласка, введіть текст або завантажте файл."

    # -------------------------------------------------------------------------
    # 2. ЦИКЛ СИНТЕЗУ ТА ОБ'ЄДНАННЯ (БЕЗ КОРЕКЦІЇ ШВИДКОСТІ)
    # -------------------------------------------------------------------------
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache() 
    
    full_audio = AudioSegment.empty()
    all_accented_text = []
    
    for i, segment_text in enumerate(segments_to_process):
        if not segment_text.strip():
            continue
            
        print(f"Synthesizing segment {i+1}/{len(segments_to_process)}: {len(segment_text)} chars.")
        
        temp_wav_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
                # Синтез сегмента на нормальній швидкості
                _, accented_text = ukr_tts.tts(segment_text, speaker_name, Stress.Dictionary.value, fp)
                all_accented_text.append(accented_text)
                temp_wav_path = fp.name

            segment_audio = AudioSegment.from_file(temp_wav_path)
            full_audio += segment_audio
            
        except RuntimeError as e:
            if 'out of memory' in str(e):
                print(f"CUDA OOM on segment {i+1}. Try reducing SEGMENT_LIMIT.")
                raise gr.Error("Помилка пам'яті GPU. Спробуйте зменшити ліміт символів.")
            raise e
        finally:
            if temp_wav_path and os.path.exists(temp_wav_path):
                os.remove(temp_wav_path) 

    # 3. ЗБЕРЕЖЕННЯ І ФІНАЛЬНА КОРЕКЦІЯ ШВИДКОСТІ
    
    actual_duration_ms = len(full_audio)
    print(f"Total synthesized audio duration: {actual_duration_ms / 1000:.2f} seconds.")
    
    # Парсинг цільового часу (наприклад, "8:00" -> 480000 мс)
    target_duration_ms = None
    if target_duration_str and re.match(r'^\d{1,2}:\d{2}$', target_duration_str.strip()):
        try:
            minutes, seconds = map(int, target_duration_str.strip().split(':'))
            target_duration_ms = (minutes * 60 + seconds) * 1000
        except ValueError:
            pass
    
    
    final_audio = full_audio
    
    # Корекція швидкості, якщо цільовий час задано і фактичний довший
    if target_duration_ms is not None and target_duration_ms > 0 and actual_duration_ms > target_duration_ms:
        speed_factor = actual_duration_ms / target_duration_ms
        
        # Обмеження прискорення до x2.0 для збереження якості
        if speed_factor > 2.0: 
             print(f"Warning: Speed factor {speed_factor:.2f} too high. Limiting to x2.0")
             speed_factor = 2.0
             # Перерахунок цільового часу, який ми фактично досягнемо
             target_duration_ms = actual_duration_ms / 2.0 

        print(f"Final audio acceleration required! Speed factor: x{speed_factor:.2f}")
        
        final_output_path_temp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        
        try:
            # Використання pydub з FFmpeg для зміни темпу без зміни тону
            full_audio.export(
                final_output_path_temp,
                format="wav",
                parameters=[
                    "-filter:a", 
                    f"atempo={speed_factor:.3f}"
                ]
            )
            final_audio = AudioSegment.from_file(final_output_path_temp)
            os.remove(final_output_path_temp)
            
            # Якщо після прискорення залишився час (наприклад, через обмеження x2.0), додаємо тишу
            if len(final_audio) < target_duration_ms:
                 silence_ms = target_duration_ms - len(final_audio)
                 final_audio += AudioSegment.silent(duration=silence_ms)
                 
        except Exception as e:
             if 'No such file or directory' in str(e) or 'pydub.exceptions.CouldntEncodeError' in str(e):
                 gr.Warning("Помилка: FFmpeg не знайдено. Повернуто файл на нормальній швидкості. Встановіть FFmpeg та додайте його до PATH.")
             else:
                 gr.Warning(f"Невідома помилка прискорення: {e}. Повернуто файл на нормальній швидкості.")
             
             # В разі помилки повертаємо оригінальний файл
             final_audio = full_audio


    # Збереження фінального аудіо (скоригованого або оригінального)
    final_output_path = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    final_audio.export(final_output_path, format="wav")
    
    final_accented_text = " ".join(all_accented_text)
    
    print(f"Final duration: {len(final_audio) / 1000:.2f} seconds.")

    return final_output_path, final_accented_text

with open("README.md") as file:
    article = file.read()
    article = article[article.find("---\n", 4) + 5 : :]


# --- ОНОВЛЕНА СЕКЦІЯ ВХОДІВ (INPUTS) ---
iface = gr.Interface(
    fn=tts,
    inputs=[
        gr.components.Textbox(
            label="1. Введіть текст:",
            value="Введіть, будь ласка, своє речення. Або завантажте файл.",
        ),
        # Підтримка .txt та .srt
        gr.components.File(
            label="Або 2. Завантажте текстовий файл (.txt або .srt)",
            file_types=[".txt", ".srt"], 
            type="filepath"
        ),
        gr.components.Radio(
            label="3. Голос",
            choices=[option.value for option in VoiceOption],
            value=VoiceOption.Tetiana.value,
        ),
        # НОВИЙ ВХІД: ЦІЛЬОВА ТРИВАЛІСТЬ
        gr.components.Textbox(
            label="4. Цільова тривалість (для прискорення). Формат: ММ:СС (наприклад, 08:00)",
            value="",
            placeholder="Залиште порожнім для нормальної швидкості."
        ),
    ],
    outputs=[
        gr.components.Audio(label="Output"),
        gr.components.Textbox(label="Наголошений текст"),
    ],
    title="🤖💬🇺🇦 - ESPNET",
    description="Україномовний🇺🇦 TTS за допомогою ESPNET (щоб вручну поставити наголос, використовуйте + перед голосною).",
    article=article,
    # Приклади оновлено
    examples=[
        [
            "Привіт, як тебе звати? Це довге речення для перевірки.",
            None, 
            VoiceOption.Tetiana.value,
            "", # Нормальна швидкість
        ],
        [
            "Це має бути швидко. Дуже швидко. Бо часу обмаль!",
            None, 
            VoiceOption.Dmytro.value,
            "00:05", # Прискорення, щоб вкластися в 5 секунд
        ],
    ],
)
iface.queue()
iface.launch()