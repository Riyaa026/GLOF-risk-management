import os
import shutil
import json

src = "/home/sid/Projects/GLOF"
dst = "/home/sid/Projects/riya/GLOF"

log_file = "/home/sid/Projects/GLOF/cleanup_log.txt"
with open(log_file, "w") as f:
    f.write("Starting copy and clean process...\n")

def log(msg):
    with open(log_file, "a") as f:
        f.write(msg + "\n")

if not os.path.exists("/home/sid/Projects/riya"):
    os.makedirs("/home/sid/Projects/riya")

if os.path.exists(dst):
    shutil.rmtree(dst)

# Filter function to ignore specific directories during copy
def ignore_patterns(path, names):
    ignored = set()
    for name in names:
        if name in ['.git', '.venv', 'build', 'dist', 'node_modules', '__pycache__', '.pytest_cache', 'cache', '.ipynb_checkpoints', 'logs', 'checkpoints', 'Glacier-lake-outburst-flood-risk-and-prediction-pipeline']:
            ignored.add(name)
    return ignored

log(f"Copying {src} to {dst}...")
try:
    shutil.copytree(src, dst, ignore=ignore_patterns, symlinks=False)
except Exception as e:
    log(f"Error copying: {e}")

log("Starting cleanup loop...")
# Clean up other files
for root, dirs, files in os.walk(dst, topdown=False):
    for name in files:
        if name in ['.gitignore', 'firebase.json', 'vercel.json', 'render.yaml'] or name.startswith('.env') or name.endswith('.pdf'):
            path = os.path.join(root, name)
            try:
                os.remove(path)
                log(f"Removed {path}")
            except Exception as e:
                log(f"Error removing {path}: {e}")
                
    for name in dirs:
        if name in ['__pycache__', '.ipynb_checkpoints']:
            path = os.path.join(root, name)
            try:
                shutil.rmtree(path)
                log(f"Removed dir {path}")
            except Exception as e:
                log(f"Error removing dir {path}: {e}")

# Vercel deployment config
vercel_path = os.path.join(dst, 'vercel.json')
with open(vercel_path, 'w') as f:
    f.write('{\n  "version": 2,\n  "builds": [\n    { "src": "run_pipeline.py", "use": "@vercel/python" }\n  ],\n  "routes": [\n    { "src": "/(.*)", "dest": "run_pipeline.py" }\n  ]\n}\n')
log("Added vercel.json")

# Check JS/TS
is_js = False
has_package = os.path.exists(os.path.join(dst, 'package.json'))
for root, dirs, files in os.walk(dst):
    for name in files:
        if name.endswith('.js') or name.endswith('.ts'):
            is_js = True
            break
    if is_js:
        break

if is_js and not has_package:
    log("Project has JS/TS files but no package.json! Adding a basic package.json...")
    with open(os.path.join(dst, 'package.json'), 'w') as f:
        json.dump({"name": "shareable_project", "version": "1.0.0", "description": "Auto-generated package.json"}, f, indent=2)

log("Process finished successfully.")
