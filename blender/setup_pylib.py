"""Install the extra modules into a local folder for Blender's own Python.  python setup_pylib.py /path/to/blender"""
import glob, os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(os.path.realpath(shutil.which(sys.argv[1]) or sys.argv[1]))
py = sorted(glob.glob(root + "/*/python/bin/python3*"))[0]
subprocess.run([py, "-m", "pip", "install", "-q", "--target", HERE + "/pylib", "shapely", "xatlas", "pillow"], check=True)
for d in glob.glob(HERE + "/pylib/numpy*"): shutil.rmtree(d)          # Blender brings its own numpy
