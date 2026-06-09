import os
import subprocess
import time
import webbrowser
import socket

project_path = r"C:\Users\Simon\Desktop\AI-analysverktyg_GR"
python_exe = os.path.join(project_path, ".venv", "Scripts", "python.exe")


def find_free_port(start_port=8501, max_tries=20):
    for port in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("Kunde inte hitta en ledig port.")


if __name__ == "__main__":
    os.chdir(project_path)

    port = find_free_port()

    creation_flags = 0
    if os.name == "nt":
        creation_flags = subprocess.CREATE_NO_WINDOW

    subprocess.Popen(
        [
            python_exe,
            "-m",
            "streamlit",
            "run",
            "src/main.py",
            "--server.headless=true",
            f"--server.port={port}",
        ],
        cwd=project_path,
        creationflags=creation_flags,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    time.sleep(3)
    webbrowser.open(f"http://localhost:{port}")