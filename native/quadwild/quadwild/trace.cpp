#include <cstdlib>
#include "trace.h"

#include <tracing/tracer_interface.h>

bool trace2(const char *filename_prefix)
{
    TraceMesh traceTrimesh;
    return trace(filename_prefix, traceTrimesh);
}

bool trace(const std::string& filename_prefix, TraceMesh& traceTrimesh)
{
    std::string meshFilename = filename_prefix + ".obj";
    std::string fieldFilename = filename_prefix + ".rosy";
    std::string sharpFilename = filename_prefix + ".sharp";

    std::cout<<"Loading Remeshed M:"<<meshFilename.c_str()<<std::endl;
    std::cout<<"Loading Rosy Field:"<<fieldFilename.c_str()<<std::endl;
    std::cout<<"Loading Sharp F:"<<sharpFilename.c_str()<<std::endl;

    //Mesh load
    printf("Loading the mesh \n");
    bool loadedMesh=traceTrimesh.LoadMesh(meshFilename);
    if (!loadedMesh) {
        std::cerr << "failed to load mesh from " << meshFilename << std::endl;
        return false;
    }
    traceTrimesh.UpdateAttributes();

    //Field load
    bool loadedField=traceTrimesh.LoadField(fieldFilename);
    if (!loadedField) {
        std::cerr << "failed to load field from " << fieldFilename << std::endl;
        return false;
    }
    traceTrimesh.UpdateAttributes();

    //Sharp load
    bool loadedFeatures=traceTrimesh.LoadSharpFeatures(sharpFilename);
    if (!loadedFeatures) {
        std::cerr << "failed to load features from " << sharpFilename << std::endl;
        return false;
    }
    traceTrimesh.SolveGeometricIssues();
    traceTrimesh.UpdateSharpFeaturesFromSelection();

    //preprocessing mesh
    PreProcessMesh(traceTrimesh);

    //initializing graph
    VertexFieldGraph<TraceMesh> VGraph(traceTrimesh);
    VGraph.InitGraph(false);

    //INIT TRACER
    typedef PatchTracer<TraceMesh> TracerType;
    TracerType PTr(VGraph);
    auto env=[](const char* n,double d){const char* v=getenv(n);return v?atof(v):d;};
    TraceMesh::ScalarType Drift=env("QW_DRIFT",100);
    bool add_only_needed=true;
    bool final_removal=true;
    bool meta_mesh_collapse=true;
    bool force_split=env("QW_FORCE",0)>0;
    PTr.sample_ratio=env("QW_SAMPLE",0.01);
    PTr.CClarkability=env("QW_CLARK",1);
    PTr.split_on_removal=env("QW_SPLITREM",1)>0;
    PTr.away_from_singular=env("QW_AWAY",1)>0;
    PTr.match_valence=env("QW_MATCH",1)>0;
    PTr.check_quality_functor=false;
    PTr.MinVal=env("QW_MINVAL",3);
    PTr.MaxVal=env("QW_MAXVAL",5);
    PTr.Concave_Need=env("QW_CONC",1);

    //TRACING
    PTr.InitTracer(Drift,false);
    RecursiveProcess<TracerType>(PTr,Drift, add_only_needed,final_removal,true,meta_mesh_collapse,force_split,true,false);
    PTr.SmoothPatches();
    SaveAllData(PTr,filename_prefix,0,false,false);
    return true;
}
