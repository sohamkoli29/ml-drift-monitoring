# Deploy for free on Hugging Face Spaces

Hugging Face Spaces runs one Docker container for free (2 CPUs, 16 GB RAM, no card).
`docker/space/Dockerfile` builds a single-container version of the platform:
`python -m driftops.services.allinone` starts the inference API, monitor, retrain worker
and gateway inside one container. Data download and training of v1 happen while the image
builds, so the app starts in seconds.

What to expect: the URL is `https://<username>-<space-name>.hf.space`. The Space sleeps
after 48 hours with no visitors and wakes on the next visit (about a minute). Every
restart returns it to a clean demo state (v1, empty log).

## One-time setup

1. Create an account at https://huggingface.co (free).
2. Create an access token: **Settings > Access Tokens > Create new token**, type **Write**.
   Copy it; it is used as the password when pushing.
3. Create the Space: **https://huggingface.co/new-space**
   - Space name: `drift-loop`
   - License: any (for example MIT)
   - Space SDK: **Docker**, template **Blank**
   - Hardware: **CPU basic (free)**
   - Visibility: Public
   - Create Space.

## Deploy (Windows cmd)

Hugging Face rejects binary files pushed through git, and the Space needs its own
`README.md` header and a `Dockerfile` at the root. So deploy a separate branch with no
history that holds only what the Space needs.

```bat
cd /d E:\Projects\majorproject
git status
```

Commit or stash any changes first so `git status` is clean.

```bat
git checkout --orphan space
git rm -r --cached -q .
copy /Y docker\space\Dockerfile Dockerfile
copy /Y docker\space\README.md README.md
git add -A
git rm -r --cached -q docs\architecture.png docs\screenshot-how-drift-is-fixed.png
git commit -m "Deploy to Hugging Face Space"
git remote add space https://huggingface.co/spaces/sohamkoli29/drift-loop
git push --force space space:main
```

When asked to sign in, use your Hugging Face **username** and the **access token** as the
password.

Return to your normal branch afterwards:

```bat
git checkout -f main
del Dockerfile
```

`git checkout -f main` brings back the normal README.md.

## Watch it build

Open https://huggingface.co/spaces/sohamkoli29/drift-loop. The **Logs** tab shows the
build: installing packages, building the app, then downloading the data and training v1
(a few minutes in total). When the status turns **Running**, the app appears on the page.
The direct link is https://sohamkoli29-drift-loop.hf.space (use this in your report and
when sharing). The main README's "Live demo" line already points there; if you used a
different username or Space name, change that line and push to GitHub.

## Update after a code change

Commit on `main` and push to GitHub as usual, then recreate the space branch from main and push it again:

```bat
git branch -D space
git checkout --orphan space
git rm -r --cached -q .
copy /Y docker\space\Dockerfile Dockerfile
copy /Y docker\space\README.md README.md
git add -A
git rm -r --cached -q docs\architecture.png docs\screenshot-how-drift-is-fixed.png
git commit -m "Deploy to Hugging Face Space"
git push --force space space:main
git checkout -f main
del Dockerfile
```

## If something goes wrong

| symptom | fix |
|---|---|
| push rejected: "binary files" | a binary file is still in the commit; check `git status` before committing and remove it with `git rm --cached <file>` |
| push asks for a password and fails | use the access token (type Write), not your account password |
| build fails at "download" | OpenML was unreachable; the build retries with a GitHub copy of the same data. Restart the build from the Space's Settings |
| Space shows "Runtime error" | open Logs; lines starting with `allinone:` show which service stopped |
| page loads but header says "Model offline" | wait 10 seconds after a wake-up; the API loads the model first |
