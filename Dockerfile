# ========== BASE IMAGE ==========
FROM pytorch/pytorch:2.4.0-cpu



# Disable Python buffering for logs
ENV PYTHONUNBUFFERED=1

# Set working directory inside the container
WORKDIR /app

# ========== SYSTEM DEPENDENCIES ==========
RUN apt-get update && \
    apt-get install -y ffmpeg git && \
    rm -rf /var/lib/apt/lists/*

# ========== PYTHON DEPENDENCIES ==========
# Copy requirements from your local app/ folder
COPY app/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# ========== APP SETUP ==========
# Copy the app source code
COPY app/main.py ./main.py

# Set entrypoint (run main.py by default)
ENTRYPOINT ["python", "main.py"]
