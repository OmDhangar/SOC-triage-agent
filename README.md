---
title: SOC Triage Environment
emoji: 🛡️
colorFrom: blue
colorTo: red
sdk: docker
pinned: false
---

# 🛡️ SOC Triage Environment (OpenEnv)

> **Meta PyTorch OpenEnv Hackathon 2026** — An advanced AI agent training environment designed to simulate real-world Security Operations Center (SOC) alert triage.

![Banner](https://img.shields.io/badge/OpenEnv-1.0.0-blue)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![MITRE ATT&CK](https://img.shields.io/badge/MITRE-ATT%26CK-red)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 🎯 What Is This?

The **SOC Triage Environment** is a deterministic, synthetic training ground for AI agents to master the most critical daily task of a security analyst: **triage**. 

In a real SOC, analysts are overwhelmed by thousands of alerts. "Alert fatigue" leads to missed attacks and burnout. This project provides a safe, reproducible environment to train agents that can:
1.  **Classify** threats (Malware, APT, Phishing, etc.)
2.  **Assess Severity** (Critical to Info)
3.  **Score Risk** on a granular 0–10 scale.
4.  **Recommend Actions** (Isolate, Block, Escalate).
5.  **Correlate Incidents** link related alerts into a single chain.
6.  **Summarize Findings** using professional security terminology.

All scenarios are based on the **MITRE ATT&CK®** framework, ensuring that the training signal is directly transferable to real-world production environments.

---

## 🏗️ Project Architecture

````carousel
```mermaid
graph TD
    A[inference.py - Agent] -->|HTTP POST| B[FastAPI Server - app.py]
    B --> C[SocTriageEnvironment - Core Engine]
    C --> D[Scenario Loader - scenarios/*.json]
    C --> E[6-Layer Parser]
    C --> F[6-Component Scorer]
    C --> G[Penalty System]
```
<!-- slide -->
### File Structure
*   `inference.py`: The "brain" — runs the agent, calls the LLM, and logs results.
*   `server/app.py`: The "body" — FastAPI wrapper exposing the OpenEnv API.
*   `server/soc_environment.py`: The "heart" — contains all scoring logic and parsing.
*   `models.py`: Shared typed dataclasses for observations and actions.
*   `scenarios/`: JSON data for easy, medium, and hard tasks.
````

---

## 🚀 Getting Started

### 1. Prerequisites
*   Python 3.11+
*   A Hugging Face Token (`HF_TOKEN`) or OpenAI API Key.

### 2. Installation
```bash
# Clone the repository
git clone https://github.com/your-username/soc-triage-env.git
cd soc-triage-env

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Launching the Environment
You must have the server running for the agent to connect.
```bash
# Start the FastAPI server
cd server
uvicorn app:app --host 0.0.0.0 --port 7860 --reload
```
dockerbuild:
docker build -t soc-triage .
docker run -p 7860:7860 soc-triage
> [!TIP]
> The server will be live at `http://localhost:7860`. You can check the health at `/health`.

### 4. Running the Agent
Open a new terminal and run:
```bash
# Set your environment variables (or use a .env file)
export HF_TOKEN="your_token_here"
export MODEL_NAME="Qwen/Qwen2.5-7B-Instruct" # Or any router-supported model

# Run the inference script
python inference.py
```

---

## 🧠 The Core Engine: Scoring & Parsing

The environment is designed to be **extremely resilient** to inconsistent LLM outputs.

### 🛡️ 6-Layer Action Parser
The engine never "crashes" on bad JSON. It tries 6 different ways to understand the agent:
1.  **Direct Dict**: If the input is already a Python dictionary.
2.  **Clean JSON**: Standard `json.loads()`.
3.  **Markdown Fences**: Extracts JSON from ` ```json ... ``` ` blocks.
4.  **Buried JSON**: Finds the outermost `{ }` in a block of prose.
5.  **Regex Extraction**: Searches for field keywords (e.g., "Classification: Malware").
6.  **Safe Fallback**: If all else fails, it returns a "neutral" action to keep the episode moving.

### 📊 6-Component Scorer
Weights are tuned to prioritize the most critical analyst decisions:

| Component | Weight | Logic |
| :--- | :--- | :--- |
| **Classification** | 25% | Categorical match (Partial credit for adjacent classes). |
| **Severity** | 20% | Ordinal distance (e.g., High vs. Critical). |
| **Action** | 20% | Tier distance (Isolating vs. Monitoring). |
| **Correlation** | 20% | Jaccard Similarity of Alert IDs. |
| **Summary** | 10% | Keyword overlap (Bonus for terms like `Mimikatz`). |
| **Risk Score** | 05% | Continuous proximity (0.0 to 10.0). |

---

## 🧪 Scenarios

| ID | Difficulty | Steps | Storyline |
| :--- | :--- | :--- | :--- |
| `easy_001` | Easy | 1 | A clear PowerShell malware download from a known C2 IP. |
| `medium_001` | Medium | 3 | Phishing → Credential Theft → Lateral Movement. (Multi-step reveal). |
| `hard_001` | Hard | 5 | APT29 Campaign: Token theft, LSASS dump, DNS tunneling, and a **false positive trap**. |

---

## 🛠️ Troubleshooting

> [!WARNING]
> **Model Not Supported**: If you see this error, ensure the `MODEL_NAME` in your `.env` is supported by the Hugging Face router (`https://router.huggingface.co/v1`). Models like `Qwen/Qwen2.5-7B-Instruct` or `meta-llama/Llama-3.1-8B-Instruct` are usually safe bets.

> [!IMPORTANT]
> **Server Connection**: Always ensure the server is running on port 7860 before starting `inference.py`. If you are running in Docker, map the port correctly: `docker run -p 7860:7860 soc-triage`.

---

## 📜 License
Distrubuted under the **MIT License**. See `LICENSE` for more information.

## 👥 Citation
If you use this environment for research or benchmarking, please cite:
```bibtex
@misc{soc-triage-env-2026,
  author = {Meta PyTorch OpenEnv Hackathon},
  title = {SOC Triage Environment: An AI-Assisted Security Operations Toolkit},
  year = {2026},
  url = {https://github.com/your-username/soc-triage-env}
}
```