# Render deployment

This project is configured for a Python 3.12.8 Render web service in Singapore.

- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true`
- Health check: `/_stcore/health`
- Blueprint: `render.yaml`

Render deploys from the repository's `main` branch after the project source is pushed.
The free instance may spin down when idle. The first request after inactivity can take longer while it starts.

For 502/504 responses, check the Render deploy and runtime logs first. These are platform/proxy responses and cannot always be handled inside the Streamlit application itself.

## Repository root directory

The application files are stored in `Retail-Sales-Forecasting-Inventory-Optimization/` inside the GitHub repository. Configure Render's **Root Directory** to that exact path so build and start commands run beside `requirements.txt`, `render.yaml`, and `app/streamlit_app.py`.

The repository pins Python using `.python-version` (`3.12.8`) to match the tested dependency set.
