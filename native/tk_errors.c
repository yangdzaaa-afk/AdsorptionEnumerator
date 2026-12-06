/* Qualify empty Tk request intervals, real errors and explicit synchronization.
 * The Tk root remains withdrawn. No existing window or resource is touched.
 */
#define _GNU_SOURCE
#include <tk.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int caught;
static int error_code;
static int capture(ClientData data,XErrorEvent *event)
{
    (void)data;caught++;error_code=event->error_code;return 0;
}
#define CHECK(test) do {if (!(test)) {fprintf(stderr,"Tk interval check failed at line %d\n",__LINE__);return 10;}} while(0)
#define LOAD(variable,library,name) *(void **)(&variable)=dlsym(library,name);CHECK(variable)

int main(int argc,char **argv)
{
    int enabled=argc==1 || strcmp(argv[1],"disabled");
    int owner=argc==1 || strcmp(argv[1],"nonowner");
    char pid[32];snprintf(pid,sizeof pid,"%ld",(long)getpid()+(owner?0:1));
    setenv("ADSORPTION_X11_GUI_PID",pid,1);
    setenv("ADSORPTION_X11_RASTER",enabled?"1":"0",1);
    enabled=enabled && owner;
    void *tcl=dlopen("libtcl8.6.so",RTLD_NOW|RTLD_GLOBAL);
    void *tk=dlopen("libtk8.6.so",RTLD_NOW|RTLD_GLOBAL);
    CHECK(tcl && tk);
    void (*find_executable)(const char *);
    Tcl_Interp *(*create_interp)(void);
    void (*delete_interp)(Tcl_Interp *);
    int (*tcl_init)(Tcl_Interp *),(*tk_init)(Tcl_Interp *),(*eval)(Tcl_Interp *,const char *);
    const char *(*result)(Tcl_Interp *);
    Tk_Window (*main_window)(Tcl_Interp *);
    Tk_ErrorHandler (*create)(Display *,int,int,int,Tk_ErrorProc *,ClientData);
    void (*remove_handler)(Tk_ErrorHandler);
    LOAD(find_executable,tcl,"Tcl_FindExecutable");LOAD(create_interp,tcl,"Tcl_CreateInterp");
    LOAD(delete_interp,tcl,"Tcl_DeleteInterp");LOAD(tcl_init,tcl,"Tcl_Init");
    LOAD(tk_init,tk,"Tk_Init");LOAD(eval,tcl,"Tcl_Eval");LOAD(result,tcl,"Tcl_GetStringResult");
    LOAD(main_window,tk,"Tk_MainWindow");
    LOAD(create,RTLD_DEFAULT,"Tk_CreateErrorHandler");LOAD(remove_handler,RTLD_DEFAULT,"Tk_DeleteErrorHandler");
    find_executable(argv[0]);Tcl_Interp *interp=create_interp();CHECK(interp);
    if (tcl_init(interp)!=TCL_OK || tk_init(interp)!=TCL_OK) {fputs(result(interp),stderr);return 11;}
    CHECK(eval(interp,"wm withdraw .; package present Tk")==TCL_OK);
    CHECK(!strncmp(result(interp),"8.6.",4));
    Display *display=Tk_Display(main_window(interp));CHECK(display);
    XSync(display,False);
    XNoOp(display);unsigned long start=NextRequest(display);
    for (unsigned i=0;i<200;i++) {
        Tk_ErrorHandler h=create(display,-1,-1,-1,NULL,NULL);remove_handler(h);
    }
    unsigned long empty_requests=NextRequest(display)-start;
    CHECK(enabled ? empty_requests==0 : empty_requests>0);
    /* Long runs must periodically synchronize to bound pending Tk cleanup. */
    XSync(display,False);XNoOp(display);start=NextRequest(display);
    for (unsigned i=0;i<2000;i++) {
        Tk_ErrorHandler h=create(display,-1,-1,-1,NULL,NULL);remove_handler(h);
    }
    CHECK(NextRequest(display)>start);
    /* Explicit caller synchronization always reaches the server. */
    start=NextRequest(display);XSync(display,False);CHECK(NextRequest(display)>start);
    Pixmap invalid=XCreatePixmap(display,DefaultRootWindow(display),1,1,DefaultDepth(display,DefaultScreen(display)));
    XFreePixmap(display,invalid);XSync(display,False);
    Tk_ErrorHandler h=create(display,-1,-1,-1,capture,NULL);
    XFreePixmap(display,invalid);XSync(display,False);
    CHECK(caught==1 && error_code==BadPixmap);
    remove_handler(h);
    /* Empty inner handlers must not consume an outer handler's older error. */
    h=create(display,-1,-1,-1,capture,NULL);XFreePixmap(display,invalid);
    for (unsigned i=0;i<20;i++) {
        Tk_ErrorHandler inner=create(display,-1,-1,-1,NULL,NULL);remove_handler(inner);
    }
    XSync(display,False);CHECK(caught==2);remove_handler(h);
    h=create(display,-1,-1,-1,NULL,NULL);
    start=NextRequest(display);XSync(display,True);CHECK(NextRequest(display)>start);remove_handler(h);
    XSync(display,False);XNoOp(display);start=NextRequest(display);
    for (unsigned i=0;i<20;i++) {
        h=create(display,-1,-1,-1,NULL,NULL);
        Tk_ErrorHandler inner=create(display,-1,-1,-1,NULL,NULL);remove_handler(inner);remove_handler(h);
    }
    CHECK(enabled ? NextRequest(display)==start : NextRequest(display)>start);
    CHECK(eval(interp,"destroy .")==TCL_OK);delete_interp(interp);
    printf("{\"tk_cases\":6,\"enabled\":%s,\"errors_caught\":%d}\n",enabled?"true":"false",caught);
    return 0;
}
