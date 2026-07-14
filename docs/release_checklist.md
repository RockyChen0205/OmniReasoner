# Release Checklist

Before publishing OmniReasoner:

Run these checks before publishing:

```bash
find . -type f -size +20M
find . -type d \( -name output -o -name outputs -o -name logs -o -name .venv \)
```

Also scan for private absolute paths, API key assignments, internal endpoints,
and generated benchmark outputs. The scan should return no project files except
this checklist if you choose to search for the words used here.

Expected:

- No generated datasets.
- No videos or checkpoints.
- No private absolute paths.
- No API keys.
- No benchmark prediction outputs.
- Public examples use user-provided environment variables.
