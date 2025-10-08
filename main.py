import os
import torch
import whisper
import json
import yt_dlp
import google.generativeai as genai
from dotenv import load_dotenv
import random
import re
import time

# Load environment variables from .env file
load_dotenv()
device = "cuda" if torch.cuda.is_available() else "cpu"

def sanitize_filename(filename):
    """Removes invalid characters from a string to make it a valid filename."""
    # Remove invalid characters
    sanitized = re.sub(r'[\\/*?:"<>|]', "", filename)
    # Replace long spaces with a single space and trim
    return " ".join(sanitized.split()).strip()

def download_audio(url, max_attempts=3):
    """Downloads audio from a YouTube URL and returns the filename.
    Proxy rotation: read PROXIES from env (comma-separated), pick random proxy per attempt,
    avoid repeating proxies until exhausted, and retry up to max_attempts.
    """
    proxy_env = os.getenv("PROXIES", "")
    proxy_list = [p.strip() for p in proxy_env.split(",") if p.strip()]
    if not proxy_list:
        proxy_list = [None]

    tried = set()
    last_exc = None

    for attempt in range(1, max_attempts + 1):
        # choose a proxy randomly, preferring untried ones
        candidates = [p for p in proxy_list if p not in tried] or proxy_list
        proxy = random.choice(candidates)
        tried.add(proxy)

        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': {'default': '%(title)s.%(ext)s'},
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'mp3',
                'preferredquality': '192',
            }],
            'quiet': True,
        }
        if proxy:
            ydl_opts['proxy'] = proxy
            print(f"Attempt {attempt}: using proxy {proxy}")
        else:
            print(f"Attempt {attempt}: no proxy")

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                original_filepath = ydl.prepare_filename(info)
                # The final filename will have the .mp3 extension
                audio_filename = f"{os.path.splitext(original_filepath)[0]}.mp3"
                print(f"Audio downloaded and saved as: {audio_filename}")
                return audio_filename
        except Exception as e:
            print(f"Download attempt {attempt} failed with proxy {proxy}: {e}")
            last_exc = e
            # small randomized backoff before next attempt
            backoff = 0.5 + random.random() * 1.5            
            time.sleep(backoff)

    # If all attempts fail, re-raise the last exception for upstream handling
    if last_exc:
        raise last_exc

def ask_gemini(text_prompt):
    """Sends a prompt to the Gemini API and returns the response."""
    try:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY environment variable not set.")
        
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        print("\n--- Sending to Gemini ---")
        response = model.generate_content(text_prompt)
        return response.text

    except Exception as e:
        print(f"An error occurred with the Gemini API: {e}")
        return None

def transcribe_and_process(audio_file, whisper_model, source_url):
    """Transcribes an audio file, sends it to Gemini, and saves the result."""
    try:
        # 1. Detect language from the first 30 seconds
        audio = whisper.load_audio(audio_file)
        audio_segment = whisper.pad_or_trim(audio)
        mel = whisper.log_mel_spectrogram(audio_segment, n_mels=whisper_model.dims.n_mels).to(device)
        _, probs = whisper_model.detect_language(mel)
        detected_language = max(probs, key=probs.get)
        print(f"Detected language: {detected_language}")

        # 2. Transcribe the full audio file
        print("Transcribing the full audio...")
        transcription_result = whisper_model.transcribe(audio_file, language=detected_language, fp16=(device=="cuda"))
        transcribed_text = transcription_result["text"]

        # 3. Create a detailed prompt and send to Gemini
        prompt = f"""
        From the following recipe transcript, extract the key details into a valid JSON object.
        The JSON object should have the following keys: "dish_name", "ingredients", "utensils", and "steps".
        - "dish_name" should be a string.
        - "ingredients" should be an array of strings.
        - "utensils" should be an array of strings.
        - "steps" should be an array of strings, with each string being a single step.

        Transcript:
        ---
        {transcribed_text}
        ---

        Your response must be only the raw JSON text, without any markdown formatting like ```json.
        """
        gemini_response_str = ask_gemini(prompt)

        if gemini_response_str:
            recipe_details = {}
            try:
                # Clean up the response to ensure it's a valid JSON string
                recipe_details = json.loads(gemini_response_str)
                print(f"\n--- Gemini's Response (Parsed) ---")
            except json.JSONDecodeError:
                print("Warning: Gemini did not return valid JSON. Saving raw response.")
                recipe_details = {"raw_response": gemini_response_str}

            # 4. Save the transcription and Gemini response to a JSON file
            output_data = {
                "source_url": source_url,
                "transcription": transcribed_text,
                "recipe_details": recipe_details
            }
            dir_name = 'recipe_and_transcription'
            os.makedirs(dir_name, exist_ok=True)
            output_filename = f"{dir_name}/{os.path.splitext(os.path.basename(audio_file))[0]}.json"
            with open(output_filename, "w", encoding="utf-8") as f:
                json.dump(output_data, f, ensure_ascii=False, indent=4)
            print(f"\nTranscription and recipe details saved to {output_filename}")

    except FileNotFoundError:
        print(f"Error: The audio file '{audio_file}' was not found.")
    except Exception as e:
        print(f"An unexpected error occurred during processing: {e}")

def main():
    print(f"Using device: {device}")
    print("Loading Whisper model...")
    whisper_model = whisper.load_model("turbo", device=device)

    links = [ 
            "https://www.youtube.com/watch?v=atZv0KZwLoc",
            "https://www.youtube.com/watch?v=d-XL05EYWrQ",
            "https://www.youtube.com/watch?v=zEH8-jU0rqs",
            "https://www.facebook.com/Cookingstudious/videos/448062843964200",
            "https://www.facebook.com/reel/1593522515146406",
            "https://www.facebook.com/reel/2580140478997394",
            "https://www.facebook.com/reel/791143070312371",
            "https://www.facebook.com/reel/2550325925332553",
            "https://www.facebook.com/Ngamcheewa/videos/295222306797413",
            "https://www.facebook.com/watch?v=1092478982869935",
            "https://www.facebook.com/watch?v=1128883152713393",
            "https://www.facebook.com/watch?v=1528499288520002",
            "https://www.facebook.com/watch?v=980050864247311",
            "https://www.facebook.com/ashusvegdelicacies/videos/810315131411877"
            "https://www.instagram.com/reel/DJQ7qgZTTj0/",
            "https://x.com/FoodNetwork/status/1969522149862851056/video/1",
            "https://www.youtube.com/shorts/lgtdcVvwb0M",
            "https://www.youtube.com/watch?v=6jAIdR0wHXU"
        ]


    for _, link in enumerate(links):
        audio_file = download_audio(link)
        if not (audio_file and os.path.exists(audio_file)):
            print("Audio download failed. Exiting.")
            return

        # Create a directory based on the audio file's name (without extension)
        dir_name = 'audio'
        os.makedirs(dir_name, exist_ok=True)

        # Move the audio file into the new directory
        new_audio_path = os.path.join(dir_name, os.path.basename(audio_file))
        os.rename(audio_file, new_audio_path)
        print(f"Moved audio to: {new_audio_path}")

        transcribe_and_process(new_audio_path, whisper_model, link)

if __name__ == "__main__":
    main()
