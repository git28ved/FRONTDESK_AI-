# The chat page in one container. It needs GROQ_API_KEY and/or GEMINI_API_KEY as environment variables.
#   docker build -t frontdesk .
#   docker run --rm -p 8000:8000 --env-file .env frontdesk
FROM python:3.13-slim

# The hotel's local time (Central Europe, with summer time). Written like this it needs no time zone database.
ENV TZ=CET-1CEST,M3.5.0,M10.5.0/3 PYTHONUNBUFFERED=1 PORT=8000

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pyproject.toml .
COPY src src
RUN pip install --no-cache-dir --no-deps .
COPY hotels hotels

# Don't run as root: a break-in then gets far fewer rights.
RUN useradd --system app
USER app

EXPOSE 8000
CMD ["python", "-m", "frontdesk.web", "--host", "0.0.0.0"]
