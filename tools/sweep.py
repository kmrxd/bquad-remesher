"""Experiment: remesh a detailed smooth shape with different field settings."""
import os, subprocess, sys, json

CONFIGS = [{}, {"QW_MINVAL": 2}, {"QW_MINVAL": 2, "QW_MAXVAL": 6}, {"QW_MAXVAL": 8}, {"QW_MATCH": 0},
           {"QW_AWAY": 0}, {"QW_SPLITREM": 0}, {"QW_CONC": 0}, {"QW_CLARK": 0}, {"QW_CLARK": 3},
           {"QW_SAMPLE": 0.05}, {"QW_SAMPLE": 0.003}, {"QW_DRIFT": 20}, {"QW_DRIFT": 400},
           {"QW_FORCE": 1}, {"QW_MATCH": 0, "QW_MINVAL": 2, "QW_MAXVAL": 8}]
if len(sys.argv) > 1 and sys.argv[1] == "one":
    sys.path.insert(0, os.getcwd())
    import bpy, bquad_remesher
    bquad_remesher.register()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_monkey_add()
    obj = bpy.context.active_object
    mod = obj.modifiers.new("s", "SUBSURF")
    mod.levels = 3
    bpy.ops.object.modifier_apply(modifier="s")
    s = bpy.context.scene.bquad
    s.target_faces = int(sys.argv[2])
    s.adaptive = 0.0
    bpy.ops.bquad.remesh()
    print("RESULT", len(bpy.context.active_object.data.polygons))
else:
    for target in (300,):
        for config in CONFIGS:
            env = dict(os.environ, **{k: str(v) for k, v in config.items()})
            out = subprocess.run([sys.executable, __file__, "one", str(target)],
                                 env=env, capture_output=True, text=True)
            line = [l for l in out.stdout.splitlines() if l.startswith("RESULT")]
            warn = [l for l in out.stdout.splitlines() if "folded" in l]
            print("SWEEP target", target, config,
                  line[-1] if line else "FAILED " + out.stderr[-200:], warn[-1:] , flush=True)
