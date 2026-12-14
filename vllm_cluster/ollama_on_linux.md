# Ollama on Linux as a service

The model files are NOT on the system partition, they are in `/storage/ollama_models`.

Ollama has to be updated manually with `curl -fsSL https://ollama.com/install.sh | sh`

Then, the following `ollama.service` file needs to be copied to `/etc/systemd/system`:

```conf
[Unit]
Description=Ollama Service
After=network-online.target

[Service]
ExecStart=/usr/local/bin/ollama serve
User=ollama
Group=ollama
Restart=always
RestartSec=3
Environment="PATH=/home/volciclab/.local/bin/:/usr/local/cuda/bin:/opt/bin/:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin"
Environment="OLLAMA_HOST=0.0.0.0:11434"
Environment="OLLAMA_CONTEXT_LENGTH=262144"
Environment="OLLAMA_MODELS=/storage/ollama_models"

[Install]
WantedBy=default.target
```

Afterwards:

`sudo systemctl daemon-reload`

and finally:

`sudo service ollama start`

Then, ollama listens on **ANY** network device, on port 11434.