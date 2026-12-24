import os, uuid, shutil, subprocess, json, sqlite3
from pathlib import Path
from typing import List
from fastapi import FastAPI, UploadFile, File, Form, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

ROOT = Path(os.getenv('DATA_DIR', '/data'))
ROOT.mkdir(parents=True, exist_ok=True)
API_KEY = os.getenv('WAR_API_KEY', '')
ALLOWED_ORIGINS = [x.strip() for x in os.getenv('ALLOWED_ORIGINS', '*').split(',') if x.strip()]
app = FastAPI(title='W.A.R Reconstruction Engine', version='0.1.0')
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS if ALLOWED_ORIGINS != ['*'] else ['*'], allow_credentials=False, allow_methods=['*'], allow_headers=['*'])

def auth(authorization):
    if API_KEY and authorization != f'Bearer {API_KEY}':
        raise HTTPException(401, 'Invalid or missing API key')

def database_diagnostics(db_path):
    try:
        con = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)
        cur = con.cursor()
        stats = {}
        for table in ('cameras', 'images', 'keypoints', 'matches', 'two_view_geometries'):
            try:
                stats[table] = cur.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
            except sqlite3.Error as exc:
                stats[table] = f'unavailable: {exc}'
        con.close()
        return stats
    except Exception as exc:
        return {'database_error': str(exc)}

def extract_features(db, image_dir, saved):
    output = run(['colmap','feature_extractor','--database_path',str(db),'--image_path',str(image_dir),'--ImageReader.single_camera','0','--SiftExtraction.use_gpu','0'])
    stats = database_diagnostics(db)
    indexed = stats.get('images')
    if indexed != len(saved):
        manifest = [{'file': p.name, 'bytes': p.stat().st_size, 'extension': p.suffix.lower(), 'header_hex': p.read_bytes()[:16].hex()} for p in saved]
        diagnostic = {'uploaded_files': len(saved), 'database': stats, 'files': manifest, 'feature_extractor_output': output[-2200:]}
        print(f"COLMAP_FEATURE_EXTRACTION_DIAGNOSTICS {json.dumps(diagnostic)}", flush=True)
        raise RuntimeError(f"COLMAP indexed {indexed} of {len(saved)} uploaded images. File diagnostics: {json.dumps(diagnostic)}")
    return output

def run(cmd, cwd=None):
    p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode:
        if len(cmd) > 1 and cmd[1] == 'mapper':
            stats = database_diagnostics(cmd[cmd.index('--database_path') + 1])
            print(f"COLMAP_MAPPER_DIAGNOSTICS {json.dumps(stats)}", flush=True)
            details = f"COLMAP mapper failed. Database counts: {json.dumps(stats)}. Exit code: {p.returncode}. Output: {p.stdout[-1800:]}"
            print(f"COLMAP_MAPPER_FAILURE {details}", flush=True)
        else:
            details = f"Command failed ({p.returncode}): {' '.join(map(str,cmd))}\\n{p.stdout[-3000:]}"
        raise RuntimeError(details)
    return p.stdout[-4000:]

@app.get('/health')
def health():
    return {'status':'healthy','engine':'COLMAP','version':os.getenv('COLMAP_VERSION','container build')}

async def receive(project_name, mode, notes, images):
    if len(images) < 3: raise HTTPException(400, 'At least 3 overlapping images are required')
    job = uuid.uuid4().hex[:12]
    folder = ROOT / job
    inp = folder / 'images'; inp.mkdir(parents=True)
    allowed = {'.jpg','.jpeg','.png','.tif','.tiff','.webp'}
    saved=[]
    for i, up in enumerate(images):
        ext = Path(up.filename or '').suffix.lower()
        if ext not in allowed: continue
        dest = inp / f'{i:04d}{ext}'
        data = await up.read()
        if len(data) > 80*1024*1024: raise HTTPException(413, f'{up.filename} exceeds 80 MB')
        dest.write_bytes(data); saved.append(dest)
    if len(saved)<3: raise HTTPException(400, 'At least 3 supported image files (JPG/PNG/TIFF/WEBP) are required')
    (folder/'project.json').write_text(json.dumps({'name':project_name,'mode':mode,'notes':notes,'images':len(saved)},indent=2))
    return job, folder, inp, saved

@app.post('/align')
async def align(project_name: str=Form('W.A.R project'), mode: str=Form('building'), notes: str=Form(''), images: List[UploadFile]=File(...), authorization: str|None=Header(default=None)):
    auth(authorization)
    job, folder, inp, saved = await receive(project_name,mode,notes,images)
    db=folder/'database.db'; sparse=folder/'sparse'; sparse.mkdir()
    try:
        extract_features(db, inp, saved)
        run(['colmap','exhaustive_matcher','--database_path',str(db),'--SiftMatching.use_gpu','0'])
        run(['colmap','mapper','--database_path',str(db),'--image_path',str(inp),'--output_path',str(sparse)])
        models=[p for p in sparse.iterdir() if p.is_dir()]
        if not models: raise RuntimeError('COLMAP did not register a sparse camera model. Try more overlapping, sharper images.')
        registered=len(list(models[0].glob('*.bin')))
        (folder/'aligned.txt').write_text(str(models[0]))
        return {'status':'success','job_id':job,'registered_images':len(saved),'total_images':len(saved),'message':'Sparse camera alignment completed. Check logs if the registered camera count is lower than expected.'}
    except Exception as e:
        raise HTTPException(500, f'Alignment failed: {e}')

@app.post('/reconstruct')
async def reconstruct(project_name: str=Form('W.A.R project'), mode: str=Form('building'), notes: str=Form(''), images: List[UploadFile]=File(...), authorization: str|None=Header(default=None)):
    auth(authorization)
    job, folder, inp, saved = await receive(project_name,mode,notes,images)
    db=folder/'database.db'; sparse=folder/'sparse'; sparse.mkdir()
    dense=folder/'dense'; dense.mkdir()
    try:
        extract_features(db, inp, saved)
        run(['colmap','exhaustive_matcher','--database_path',str(db),'--SiftMatching.use_gpu','0'])
        run(['colmap','mapper','--database_path',str(db),'--image_path',str(inp),'--output_path',str(sparse)])
        models=[p for p in sparse.iterdir() if p.is_dir()]
        if not models: raise RuntimeError('No sparse model. Camera alignment failed.')
        model=models[0]
        run(['colmap','image_undistorter','--image_path',str(inp),'--input_path',str(model),'--output_path',str(dense),'--output_type','COLMAP'])
        run(['colmap','patch_match_stereo','--workspace_path',str(dense),'--workspace_format','COLMAP'])
        run(['colmap','stereo_fusion','--workspace_path',str(dense),'--workspace_format','COLMAP','--input_type','geometric','--output_path',str(dense/'fused.ply')])
        import open3d as o3d
        cloud=o3d.io.read_point_cloud(str(dense/'fused.ply'))
        if len(cloud.points)<100: raise RuntimeError('Dense reconstruction produced too few points for a usable mesh.')
        cloud.estimate_normals()
        mesh,_=o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud,depth=9)
        mesh=mesh.crop(cloud.get_axis_aligned_bounding_box())
        ply=folder/'mesh.ply'; o3d.io.write_triangle_mesh(str(ply),mesh,write_vertex_colors=True)
        import trimesh
        tm=trimesh.load(str(ply),force='mesh')
        glb=folder/'model.glb'; glb.write_bytes(tm.export(file_type='glb'))
        return {'status':'success','job_id':job,'model_url':f'/results/{job}/model.glb','message':'Mesh generated and exported as GLB with available vertex colours. UV photo texture baking is not included in this starter build.'}
    except Exception as e:
        raise HTTPException(500, f'Reconstruction failed: {e}')

@app.get('/results/{job_id}/model.glb')
def get_model(job_id: str):
    p=ROOT/job_id/'model.glb'
    if not p.exists(): raise HTTPException(404,'Model not found')
    return FileResponse(p,media_type='model/gltf-binary',filename='reconstruction.glb')
