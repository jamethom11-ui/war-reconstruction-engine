# W.A.R Reconstruction Cloud Engine — starter

A Docker-based remote API for the W.A.R Scene Lab. The phone browser uploads overlapping photos; this service runs COLMAP on the server.

## Important limitations
- This is a starter backend, not a deployed or production-hardened service.
- The current mesh export uses vertex colours. It does **not** bake original photographs into UV textures.
- COLMAP dense reconstruction and Open3D meshing are CPU/RAM/storage intensive. A small/free hosting tier may time out or run out of memory.
- Persistent disk is required; `/data` stores uploaded images, databases and outputs.
- The browser's `/align` and `/reconstruct` requests each upload their own image set. This starter repeats sparse/dense processing rather than reusing an alignment job.
- Validate and secure this service before uploading private or sensitive imagery.

## Deploy
1. Push this folder to a private Git repository.
2. Create a Docker service on a host that supports long-running containers and persistent volumes.
3. Mount persistent storage at `/data`.
4. Set environment variables:
   - `WAR_API_KEY`: long random secret (optional but strongly recommended).
   - `ALLOWED_ORIGINS`: exact HTTPS origin serving the Scene Lab. For initial smoke testing only, `*` is the default; restrict it before real use.
   - `DATA_DIR=/data`
5. Deploy and wait for the service to become healthy.
6. Open `https://YOUR-SERVICE/health`; expected JSON includes `status: healthy`.
7. In Scene Lab, enter the service's HTTPS base URL and the same `WAR_API_KEY`, then tap **Test connection**.

## API
- `GET /health`
- `POST /align` multipart fields: `project_name`, `mode`, `notes`, repeated `images`
- `POST /reconstruct` same multipart fields
- `GET /results/{job_id}/model.glb`

## Local Docker smoke test
```bash
docker build -t war-reconstruction-engine .
docker run --rm -p 8000:8000 -e WAR_API_KEY='replace-this' -v war-data:/data war-reconstruction-engine
```
Then visit `http://localhost:8000/health` from the host computer. Do not enter localhost in the phone lab.
