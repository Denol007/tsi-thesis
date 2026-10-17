# Remote image: the Tk remote needs tkinter, which python:slim does not ship.
FROM go2-sim:latest
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3-tk tk x11-utils && rm -rf /var/lib/apt/lists/*
