import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import HfApi, create_repo

# Load environment variables
load_dotenv()

def upload_models():
    # 1. Fetch config from env
    repo_id = os.getenv("HF_REPO_ID")
    hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")

    print("=" * 60)
    print(" 🐱 MeowMood Hugging Face Model Uploader")
    print("=" * 60)

    if not repo_id:
        print("ERROR: 'HF_REPO_ID' environment variable is not set.")
        print("Please configure HF_REPO_ID in your .env file (e.g., username/mewmood-models).")
        sys.exit(1)

    if not hf_token:
        print("ERROR: 'HF_TOKEN' or 'HUGGING_FACE_HUB_TOKEN' environment variable is not set.")
        print("A write-access Hugging Face token is required to upload files.")
        sys.exit(1)

    # 2. Check local files
    project_root = Path(__file__).resolve().parent
    files_to_upload = {
        "image_model/model.pth": project_root / "backend" / "trained_modelimages" / "image_model" / "model.pth",
        "audio_model/audio_classifier.pkl": project_root / "backend" / "trained_modelimages" / "audio_model" / "audio_classifier.pkl",
        "audio_model/scaler.pkl": project_root / "backend" / "trained_modelimages" / "audio_model" / "scaler.pkl",
        "audio_model/label_encoder.pkl": project_root / "backend" / "trained_modelimages" / "audio_model" / "label_encoder.pkl",
    }

    # Verify all files exist locally
    missing_files = []
    for repo_path, local_path in files_to_upload.items():
        if not local_path.exists():
            missing_files.append(local_path)
            print(f"[-] Missing local file: {local_path}")
        else:
            print(f"[+] Found local file: {local_path} ({local_path.stat().st_size / 1024 / 1024:.2f} MB)")

    if missing_files:
        print("\nERROR: Cannot proceed with upload because required model files are missing locally.")
        sys.exit(1)

    # 3. Create repository (if it doesn't exist)
    api = HfApi(token=hf_token)
    print(f"\n[~] Connecting to Hugging Face Hub... Target Repository: {repo_id}")
    try:
        create_repo(
            repo_id=repo_id,
            token=hf_token,
            repo_type="model",
            exist_ok=True,
            private=False
        )
        print(f"[+] Repository '{repo_id}' is ready.")
    except Exception as e:
        print(f"ERROR: Failed to connect or create repository: {e}")
        sys.exit(1)

    # 4. Upload files
    print("\n[~] Uploading files to Hugging Face Hub (this might take a few minutes for larger files)...")
    for repo_path, local_path in files_to_upload.items():
        print(f" -> Uploading '{repo_path}'...")
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=repo_path,
                repo_id=repo_id,
                token=hf_token,
                repo_type="model"
            )
            print(f"    [+] Uploaded '{repo_path}' successfully.")
        except Exception as e:
            print(f"    [-] Failed to upload '{repo_path}': {e}")
            sys.exit(1)

    print("\n" + "=" * 60)
    print(" 🎉 All model files have been successfully uploaded to Hugging Face Hub!")
    print(f" Repository Link: https://huggingface.co/{repo_id}")
    print("=" * 60)

if __name__ == "__main__":
    upload_models()
