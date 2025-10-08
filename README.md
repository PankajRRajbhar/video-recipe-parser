# YouTube Recipe Extractor

This project is a Python-based pipeline that automates the process of extracting recipe details from video links (YouTube, Instagram, X, etc.). It downloads the audio, transcribes it using OpenAI's Whisper, and then uses Google's Gemini LLM to parse the transcription into a structured JSON format containing the dish name, ingredients, utensils, and steps.

## Features

- **Multi-Platform Downloader**: Downloads audio from various video platforms using `yt-dlp`.
- **Local, GPU-Accelerated Transcription**: Utilizes OpenAI's Whisper, running locally on your machine via PyTorch, for fast and accurate audio-to-text transcription. It automatically detects and uses a CUDA-enabled GPU if available.
- **AI-Powered Recipe Parsing**: Leverages the Gemini API to intelligently extract structured recipe data from unstructured text.
- **Organized Output**: Automatically creates dedicated folders for each video's audio and its corresponding structured recipe JSON file.
- **Proxy Support**: Includes a basic proxy rotation for downloading to handle potential network restrictions.

## Prerequisites

Before you begin, ensure you have the following installed:

- **Python 3.8+**
- **uv**: An extremely fast Python package installer and resolver.
- **FFmpeg**: A command-line tool for handling multimedia data. `yt-dlp` requires it to extract audio into `.mp3` format.

## Setup and Installation

Follow these steps to set up the project environment.

1.  **Clone the Repository**
    ```sh
    git clone <your-repository-url>
    cd <your-repository-directory>
    ```

2.  **Create and Activate Virtual Environment with `uv`**
    ```sh
    # Create the virtual environment
    uv venv

    # Activate the environment
    # On Windows (Command Prompt)
    .venv\Scripts\activate
    # On Windows (PowerShell)
    .venv\Scripts\Activate.ps1
    # On macOS/Linux
    source .venv/bin/activate
    ```

3.  **Install Dependencies**
    Install all required packages, including the CUDA-enabled version of PyTorch, using `uv`.
    ```sh
    uv pip install -r requirements.txt
    ```

## Configuration

The script requires an API key from Google to use the Gemini model.

1.  **Get an API Key**: Obtain your API key from Google AI Studio.

2.  **Create `.env` File**: In the root of the project, create a file named `.env`.

3.  **Add API Key**: Add your key to the `.env` file in the following format:
    ```
    GOOGLE_API_KEY="YOUR_API_KEY_HERE"
    ```

4.  **(Optional) Configure Proxies**: To use proxies for downloading, add a `PROXIES` variable to your `.env` file with a comma-separated list of proxy URLs.
    ```
    PROXIES="http://proxy1.com:8080,http://user:pass@proxy2.com:8000"
    ```

## Usage

1.  **Edit Links (Optional)**: You can modify the list of video URLs directly in the `main()` function within `main.py`.

2.  **Run the Script**: Execute the main script from your terminal.
    ```sh
    python main.py
    ```

The script will process each link, creating `audio` and `recipe_and_transcription` directories to store the downloaded audio files and the final JSON recipe details, respectively.