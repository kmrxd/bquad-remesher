"""Experiment: remesh a detailed smooth shape with different field settings."""
import os, subprocess, sys, json

CONFIGS = [(0.8, 0.3), (1.2, 0.3), (2.0, 0.3), (0.6, 0.3), (0.4, 0.3), (0.2, 0.3), (0.8, 0.0), (0.8, 1.0), (0.8, 3.0)]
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
    for target in (300, 2000):
        for thr, alpha in CONFIGS:
            env = dict(os.environ, QW_THR=str(thr), QW_ALPHA=str(alpha))
            out = subprocess.run([sys.executable, __file__, "one", str(target)],
                                 env=env, capture_output=True, text=True)
            line = [l for l in out.stdout.splitlines() if l.startswith("RESULT")]
            warn = [l for l in out.stdout.splitlines() if "folded" in l]
            print("SWEEP target", target, "thr", thr, "alpha", alpha,
                  line[-1] if line else "FAILED " + out.stderr[-200:], warn[-1:] , flush=True)
