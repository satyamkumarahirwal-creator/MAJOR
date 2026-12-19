# Deploying the Major Project live (GitHub → Render, free)

## Step 1: Upload to GitHub
1. Extract the ZIP on your computer.
2. Create a new GitHub repository (e.g. `federated-learning-healthcare-major`).
3. Click **Add file → Upload files**.
4. **IMPORTANT LESSON from the minor project:** drag the **whole folders**
   (`src` and `tests`) into the upload box, along with the root files
   (`main.py`, `app.py`, `requirements.txt`, `render.yaml`, `Procfile`,
   `README.md`, `DEPLOY.md`). If you only select files, the `src` folder is
   left behind and Render fails with `ModuleNotFoundError: No module named 'src'`.
5. The repository root must directly contain `render.yaml`, `main.py`, `app.py`
   and the `src` folder — not nested inside another folder.
6. Click **Commit changes**. Check the repo page shows the `src` folder.

## Step 2: Deploy on Render
1. Go to render.com → **New → Blueprint**.
2. Connect the GitHub repository. Leave **Blueprint Path blank**
   (do NOT select README.md — that caused the EOF error last time).
3. Click **Apply / Create**. Render reads `render.yaml` automatically:
   - Build: `pip install -r requirements.txt`
   - Start: `python main.py && python app.py`
   - Service name: `federated-learning-healthcare-major`
4. Wait 3–5 minutes. Your live link will be like
   `https://federated-learning-healthcare-major.onrender.com`

## Notes
- Training takes ~10 seconds, so the free tier starts quickly.
- Free plan sleeps after inactivity; first visit may take 30–60 s.
  Open the link once before your viva to wake it up.
- Every future GitHub commit auto-redeploys on Render.
- If a deploy fails, open the deploy **Logs** and check the last lines.

## Local run
```bash
pip install -r requirements.txt
python main.py
python app.py        # http://localhost:8000
```
