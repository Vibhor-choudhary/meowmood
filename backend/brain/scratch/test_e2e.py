import os
import sys
import time
import wave
import struct
import socket
import subprocess
import requests
from pathlib import Path
from PIL import Image

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

def generate_dummy_image(path: Path):
    """Generate a dummy 224x224 RGB image for testing."""
    img = Image.new("RGB", (224, 224), color="blue")
    img.save(path)
    print(f"[+] Dummy image created at {path}")

def generate_dummy_wav(path: Path, duration=3.0, sr=22050):
    """Generate a dummy 16-bit PCM mono WAV file with silence."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)  # 16-bit
        w.setframerate(sr)
        num_frames = int(duration * sr)
        # Write silence (zeros)
        w.writeframes(struct.pack("<" + "h" * num_frames, *[0] * num_frames))
    print(f"[+] Dummy WAV audio created at {path}")

def is_meowmood_running(url):
    """Check if the real MewMood Flask application is running at the given URL."""
    try:
        # A real MewMood instance returns 401 with {"error": "not authenticated"} for this API
        r = requests.get(f"{url}/api/user", timeout=1.5)
        return r.status_code == 401 and "not authenticated" in r.text
    except requests.exceptions.RequestException:
        return False

def get_free_port(start_port=5000):
    """Find a port starting from start_port that is free to bind on 0.0.0.0."""
    port = start_port
    while True:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("0.0.0.0", port))
            s.close()
            return port
        except socket.error:
            port += 1

def run_smoke_test():
    print("=" * 60)
    print("      🐱 MEOWMOOD E2E SMOKE TEST CLIENT 🐱")
    print("=" * 60)
    
    # 1. Determine Port and start server if necessary
    target_port = 5000
    server_process = None
    
    if is_meowmood_running(f"http://127.0.0.1:{target_port}"):
        print(f"[+] Detected existing running MewMood server on port {target_port}.")
    else:
        # Check if port 5000 is free. If not, find the next free port.
        free_port = get_free_port(5000)
        if free_port != 5000:
            print(f"[!] Port 5000 is occupied by a non-MewMood process (e.g., macOS AirPlay).")
            print(f"[~] Falling back to next available port: {free_port}")
            target_port = free_port
        else:
            print(f"[+] Port 5000 is free. Will run Flask server on port 5000.")
            target_port = 5000
            
        print(f"[~] Starting local Flask server on port {target_port}...")
        env = os.environ.copy()
        env["PORT"] = str(target_port)
        
        # Start server subprocess using virtual environment python
        python_bin = str(PROJECT_ROOT / ".venv" / "bin" / "python")
        if not os.path.exists(python_bin):
            python_bin = sys.executable  # Fallback to current python
            
        server_process = subprocess.Popen(
            [python_bin, "app.py"],
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        # Wait for server to become responsive
        max_attempts = 15
        started = False
        for i in range(max_attempts):
            time.sleep(1.0)
            if is_meowmood_running(f"http://127.0.0.1:{target_port}"):
                started = True
                print(f"[+] Local Flask server started successfully on port {target_port}!")
                break
            # Check if subprocess exited early
            ret = server_process.poll()
            if ret is not None:
                out, err = server_process.communicate()
                print(f"[-] Flask server process exited early with code {ret}")
                print(f"stdout:\n{out}\nstderr:\n{err}")
                sys.exit(1)
        
        if not started:
            print("[-] Timeout waiting for Flask server to start.")
            server_process.terminate()
            sys.exit(1)

    BASE_URL = f"http://127.0.0.1:{target_port}"

    # Create dummy test files
    dummy_img_path = PROJECT_ROOT / "backend" / "brain" / "scratch" / "temp_test_cat.jpg"
    dummy_wav_path = PROJECT_ROOT / "backend" / "brain" / "scratch" / "temp_test_meow.wav"
    generate_dummy_image(dummy_img_path)
    generate_dummy_wav(dummy_wav_path)

    # Initialize requests session to store cookies
    session = requests.Session()
    
    # Generate unique user credentials
    timestamp = int(time.time())
    email = f"e2e_test_{timestamp}@meowmood.com"
    password = "password123"
    full_name = f"E2E Tester {timestamp}"

    # Track cleanup of user account
    delete_completed = False

    try:
        # 1. Register User
        print("\n[1] Registering test user...")
        reg_payload = {
            "full_name": full_name,
            "email": email,
            "password": password,
            "confirm_password": password
        }
        r = session.post(f"{BASE_URL}/api/register", json=reg_payload)
        print(f"Response code: {r.status_code}")
        print(f"Response: {r.text}")
        assert r.status_code == 200, "Registration failed"
        reg_json = r.json()
        assert "success" in reg_json, "Response missing 'success'"
        assert reg_json["success"] is True, "'success' is not True"
        assert "redirect" in reg_json, "Response missing 'redirect'"
        
        # 2. Login User
        print("\n[2] Logging in...")
        login_payload = {
            "email": email,
            "password": password
        }
        r = session.post(f"{BASE_URL}/api/login", json=login_payload)
        print(f"Response code: {r.status_code}")
        print(f"Response: {r.text}")
        assert r.status_code == 200, "Login failed"
        login_json = r.json()
        assert "success" in login_json, "Response missing 'success'"
        assert login_json["success"] is True, "'success' is not True"
        
        # 3. Predict Image
        print("\n[3] Predicting image...")
        with open(dummy_img_path, "rb") as f:
            files = {"file": ("temp_test_cat.jpg", f, "image/jpeg")}
            data = {"file_type": "image"}
            r = session.post(f"{BASE_URL}/api/predict", files=files, data=data)
        print(f"Response code: {r.status_code}")
        print(f"Response: {r.text}")
        assert r.status_code == 200, "Image prediction endpoint failed"
        img_json = r.json()
        assert "success" in img_json, "Response missing 'success'"
        assert img_json["success"] is True, "'success' is not True"
        assert "emotion" in img_json, "Response missing 'emotion'"
        assert "confidence" in img_json, "Response missing 'confidence'"
        assert "filename" in img_json, "Response missing 'filename'"
        assert "file_type" in img_json, "Response missing 'file_type'"
        assert img_json["file_type"] == "image"
        assert "timestamp" in img_json, "Response missing 'timestamp'"
        # Check LLM Advisor field if LLM key is configured
        if os.getenv("LLM_API_KEY"):
            assert "ai_report" in img_json, "Response missing 'ai_report' though LLM_API_KEY is configured"
            assert isinstance(img_json["ai_report"], str), "'ai_report' is not a string"

        # 4. Predict Audio
        print("\n[4] Predicting audio...")
        with open(dummy_wav_path, "rb") as f:
            files = {"file": ("temp_test_meow.wav", f, "audio/wav")}
            data = {"file_type": "audio"}
            r = session.post(f"{BASE_URL}/api/predict", files=files, data=data)
        print(f"Response code: {r.status_code}")
        print(f"Response: {r.text}")
        assert r.status_code == 200, "Audio prediction endpoint failed"
        aud_json = r.json()
        assert "success" in aud_json, "Response missing 'success'"
        assert aud_json["success"] is True, "'success' is not True"
        assert "emotion" in aud_json, "Response missing 'emotion'"
        assert "confidence" in aud_json, "Response missing 'confidence'"
        assert "filename" in aud_json, "Response missing 'filename'"
        assert "file_type" in aud_json, "Response missing 'file_type'"
        assert aud_json["file_type"] == "audio"
        assert "timestamp" in aud_json, "Response missing 'timestamp'"
        if os.getenv("LLM_API_KEY"):
            assert "ai_report" in aud_json, "Response missing 'ai_report' though LLM_API_KEY is configured"

        # 5. Fetch History
        print("\n[5] Fetching prediction history...")
        r = session.get(f"{BASE_URL}/api/history")
        print(f"Response code: {r.status_code}")
        print(f"Response: {r.text}")
        assert r.status_code == 200, "History endpoint failed"
        history_json = r.json()
        assert isinstance(history_json, list), "History response is not a list"
        assert len(history_json) >= 2, "History should have at least 2 predictions"
        for pred_item in history_json:
            assert "timestamp" in pred_item, "History item missing 'timestamp'"
            assert "file_type" in pred_item, "History item missing 'file_type'"
            assert "filename" in pred_item, "History item missing 'filename'"
            assert "emotion" in pred_item, "History item missing 'emotion'"
            assert "confidence" in pred_item, "History item missing 'confidence'"
            assert "ai_report" in pred_item, "History item missing 'ai_report'"

        # 6. Fetch Statistics
        print("\n[6] Fetching user statistics...")
        r = session.get(f"{BASE_URL}/api/stats")
        print(f"Response code: {r.status_code}")
        print(f"Response: {r.text}")
        assert r.status_code == 200, "Stats endpoint failed"
        stats_json = r.json()
        assert "total_predictions" in stats_json, "Stats missing 'total_predictions'"
        assert "image_count" in stats_json, "Stats missing 'image_count'"
        assert "audio_count" in stats_json, "Stats missing 'audio_count'"
        assert "unique_emotions" in stats_json, "Stats missing 'unique_emotions'"
        assert "emotion_distribution" in stats_json, "Stats missing 'emotion_distribution'"
        assert stats_json["total_predictions"] >= 2
        assert stats_json["image_count"] >= 1
        assert stats_json["audio_count"] >= 1

        # 7. Fetch Trend Analysis
        print("\n[7] Fetching trends...")
        r = session.get(f"{BASE_URL}/api/trends")
        print(f"Response code: {r.status_code}")
        print(f"Response: {r.text}")
        assert r.status_code == 200, "Trends endpoint failed"
        trends_json = r.json()
        assert "trend_data" in trends_json, "Trends missing 'trend_data'"
        assert "anomalies" in trends_json, "Trends missing 'anomalies'"
        assert "summary" in trends_json, "Trends missing 'summary'"
        assert isinstance(trends_json["trend_data"], list)
        assert isinstance(trends_json["anomalies"], list)
        assert isinstance(trends_json["summary"], str)

        # 8. Send Chat Message
        print("\n[8] Sending message to Chat Assistant...")
        chat_payload = {
            "messages": [
                {"role": "user", "content": "How should I play with my cat if she seems angry?"}
            ]
        }
        r = session.post(f"{BASE_URL}/api/chat", json=chat_payload)
        print(f"Response code: {r.status_code}")
        print(f"Response: {r.text}")
        assert r.status_code == 200, "Chat endpoint failed"
        chat_json = r.json()
        assert "reply" in chat_json, "Chat response missing 'reply'"
        assert isinstance(chat_json["reply"], str), "Chat 'reply' is not a string"
        assert len(chat_json["reply"]) > 0, "Chat 'reply' is empty"

        # 9. Delete Account / Clean up database
        print("\n[9] Deleting test user account and records...")
        r = session.post(f"{BASE_URL}/api/delete_account")
        print(f"Response code: {r.status_code}")
        print(f"Response: {r.text}")
        assert r.status_code == 200, "Delete account endpoint failed"
        delete_json = r.json()
        assert delete_json.get("success") is True
        delete_completed = True
        print("[+] Test user and all its predictions deleted from database successfully.")

        print("\n" + "=" * 60)
        print("🎉 ALL SMOKE TESTS COMPLETED SUCCESSFULLY! 🎉")
        print("=" * 60)

    finally:
        # Clean up local files
        if dummy_img_path.exists():
            dummy_img_path.unlink()
        if dummy_wav_path.exists():
            dummy_wav_path.unlink()
        print("[+] Temporary local test files cleaned up.")

        # Clean up user if test failed before deleting
        if not delete_completed:
            try:
                print("[~] Attempting user cleanup after failure...")
                session.post(f"{BASE_URL}/api/delete_account")
            except Exception:
                pass

        # Terminate server subprocess if we started it
        if server_process is not None:
            print("[~] Shutting down Flask server process...")
            server_process.terminate()
            try:
                server_process.wait(timeout=5)
                print("[+] Flask server process stopped.")
            except subprocess.TimeoutExpired:
                server_process.kill()
                print("[+] Flask server process killed.")

if __name__ == "__main__":
    run_smoke_test()
