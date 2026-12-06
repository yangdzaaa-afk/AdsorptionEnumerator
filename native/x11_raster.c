/* Tk/Xlib adaptation of the user's vasp-workbench lossless X11 raster codec.
 * Reference: vasp-workbench native/x11_raster.c, commit ab57359.
 * Supported pixels are replaced by disjoint, exact-color solid rectangles;
 * dense images and unsupported formats retain the original XPutImage path.
 */
#define _GNU_SOURCE
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static pthread_once_t once = PTHREAD_ONCE_INIT;
static int (*original_put)(Display *,Drawable,GC,XImage *,int,int,int,int,unsigned,unsigned);
static GC (*create_gc)(Display *,Drawable,unsigned long,XGCValues *);
static int (*copy_gc)(Display *,GC,unsigned long,GC);
static int (*set_color)(Display *,GC,unsigned long);
static int (*fill_rects)(Display *,Drawable,GC,XRectangle *,int);
static int (*free_gc)(Display *,GC);
static Status (*original_alloc)(Display *,Colormap,XColor *);
static int (*query_colors)(Display *,Colormap,XColor *,int);
static int (*original_close)(Display *);
static int (*original_free_colors)(Display *,Colormap,unsigned long *,int,unsigned long);
static int (*original_sync)(Display *,Bool);
static int (*original_flush)(Display *);
static Display *palette_display;
static int palette_state;
static unsigned long palette_pixels[256];
static unsigned long palette_references[256];

static void initialize(void)
{
    void *library = dlopen("libX11.so.6",RTLD_LAZY|RTLD_LOCAL);
    if (!library) return;
#define LOAD(variable,name) *(void **)(&variable) = dlsym(library,name)
    LOAD(original_put,"XPutImage"); LOAD(create_gc,"XCreateGC");
    LOAD(copy_gc,"XCopyGC"); LOAD(set_color,"XSetForeground");
    LOAD(fill_rects,"XFillRectangles"); LOAD(free_gc,"XFreeGC");
    LOAD(original_alloc,"XAllocColor"); LOAD(query_colors,"XQueryColors");
    LOAD(original_close,"XCloseDisplay");
    LOAD(original_free_colors,"XFreeColors");
    LOAD(original_sync,"XSync"); LOAD(original_flush,"XFlush");
#undef LOAD
}

static int enabled(Display *display)
{
    const char *owner = getenv("ADSORPTION_X11_GUI_PID");
    if (!owner || strtol(owner,NULL,10) != (long)getpid()) return 0;
    const char *setting = getenv("ADSORPTION_X11_RASTER");
    if (setting && !strcmp(setting,"0")) return 0;
    return (setting && !strcmp(setting,"1")) || !strcmp(ServerVendor(display),"Moba/X");
}

/* Public Tk API tokens are opaque. No Tk structure layout is inspected.
 * A deleted handler with an empty request interval cannot receive an error.
 * Tk's periodic handler GC may nevertheless call XSync for older requests.
 * Only that internal wait is replaced by a flush; the original Tk deletion,
 * serial filtering and deferred cleanup still run. Explicit XSync and every
 * request-bearing handler retain their original behavior.
 */
typedef struct Tk_ErrorHandler_ *Tk_ErrorHandler;
typedef int Tk_ErrorProc(void *,XErrorEvent *);
static pthread_once_t tk_once=PTHREAD_ONCE_INIT;
static Tk_ErrorHandler (*original_create_handler)(Display *,int,int,int,Tk_ErrorProc *,void *);
static void (*original_delete_handler)(Tk_ErrorHandler);
static _Thread_local struct {Tk_ErrorHandler token;Display *display;unsigned long request;} handlers[256];
static _Thread_local Display *empty_handler_display;
static _Thread_local int reported_empty_sync;
static _Thread_local Display *deferred_display;
static _Thread_local unsigned deferred_syncs;

static void initialize_tk(void)
{
    void *library=dlopen("libtk8.6.so",RTLD_LAZY|RTLD_LOCAL);
    if (!library) {fputs("Adsorption transport requires the qualified Tk 8.6 runtime\n",stderr);abort();}
    *(void **)(&original_create_handler)=dlsym(library,"Tk_CreateErrorHandler");
    *(void **)(&original_delete_handler)=dlsym(library,"Tk_DeleteErrorHandler");
    if (!original_create_handler || !original_delete_handler) abort();
}

Tk_ErrorHandler Tk_CreateErrorHandler(Display *display,int error,int request,int minor,Tk_ErrorProc *proc,void *data)
{
    pthread_once(&tk_once,initialize_tk);
    Tk_ErrorHandler token=original_create_handler(display,error,request,minor,proc,data);
    if (enabled(display)) {
        for (unsigned i=0;i<256;i++) if (!handlers[i].token || handlers[i].token==token) {
            handlers[i].token=token;handlers[i].display=display;handlers[i].request=NextRequest(display);
            break;
        }
    }
    return token;
}

void Tk_DeleteErrorHandler(Tk_ErrorHandler token)
{
    pthread_once(&tk_once,initialize_tk);
    Display *previous=empty_handler_display;
    empty_handler_display=NULL;
    for (unsigned i=0;i<256;i++) if (handlers[i].token==token) {
        if (NextRequest(handlers[i].display)==handlers[i].request) empty_handler_display=handlers[i].display;
        handlers[i].token=NULL;
        break;
    }
    original_delete_handler(token);
    empty_handler_display=previous;
}

int XSync(Display *display,Bool discard)
{
    pthread_once(&once,initialize);
    if (!original_sync) abort();
    if (empty_handler_display==display && !discard && original_flush && enabled(display)) {
        /* A flush can dispatch an older error callback. Consume this scope
         * before flushing so an explicit XSync in that callback still waits. */
        empty_handler_display=NULL;
        /* Bound Tk's pending deleted-handler list even if the GUI receives
         * no server events. Changing displays also forces progress. */
        if (deferred_display==display && deferred_syncs<64) {
            deferred_syncs++;
            if (!reported_empty_sync && getenv("ADSORPTION_X11_RASTER_STATS")) {
                fputs("ADSORB_X11 deferred-empty-handler-sync\n",stderr);
                reported_empty_sync=1;
            }
            return original_flush(display);
        }
    }
    deferred_display=display;deferred_syncs=0;
    return original_sync(display,discard);
}

/* Tk 8.6 builds its 8-bit TrueColor photo palette with 256 synchronous
 * grayscale XAllocColor requests (tkImgPhInstance.c, AllocateColors).
 * Query all immutable TrueColor cells in one request, and cache only exact
 * 16-bit grayscale matches. No rounding, allocation or color approximation.
 */
Status XAllocColor(Display *display,Colormap colormap,XColor *color)
{
    pthread_once(&once,initialize);
    if (!original_alloc) { fputs("Adsorption X11 transport cannot resolve XAllocColor\n",stderr); abort(); }
    if (!color || !query_colors || !enabled(display) || color->red!=color->green ||
        color->red!=color->blue || color->red%257 || colormap!=DefaultColormap(display,DefaultScreen(display)))
        return original_alloc(display,colormap,color);
    Visual *visual=DefaultVisual(display,DefaultScreen(display));
    if (visual->class!=TrueColor || visual->bits_per_rgb!=8 ||
        visual->red_mask!=0xff0000 || visual->green_mask!=0xff00 || visual->blue_mask!=0xff)
        return original_alloc(display,colormap,color);
    if (palette_display && palette_display!=display) return original_alloc(display,colormap,color);
    if (!palette_display) {palette_display=display;palette_state=0;}
    if (!palette_state) {
        XColor colors[256];
        memset(colors,0,sizeof colors);
        for (unsigned i=0;i<256;i++) colors[i].pixel=i*0x010101ul;
        palette_state=-1;
        if (query_colors(display,colormap,colors,256)) {
            palette_state=1;
            for (unsigned i=0;i<256;i++) {
                if (colors[i].red!=i*257 || colors[i].green!=i*257 || colors[i].blue!=i*257) palette_state=-1;
                palette_pixels[i]=colors[i].pixel;
            }
        }
        if (palette_state==1 && getenv("ADSORPTION_X11_RASTER_STATS"))
            fputs("ADSORB_X11 palette=256 exact-grayscale\n",stderr);
    }
    if (palette_state!=1) return original_alloc(display,colormap,color);
    color->pixel=palette_pixels[color->red/257];
    palette_references[color->red/257]++;
    return 1;
}

int XFreeColors(Display *display,Colormap colormap,unsigned long *pixels,int count,unsigned long planes)
{
    pthread_once(&once,initialize);
    if (!original_free_colors) { fputs("Adsorption X11 transport cannot resolve XFreeColors\n",stderr); abort(); }
    if (palette_display!=display || palette_state!=1 || planes || count<=0 ||
        colormap!=DefaultColormap(display,DefaultScreen(display)))
        return original_free_colors(display,colormap,pixels,count,planes);
    unsigned long *remaining=malloc((size_t)count*sizeof(*remaining));
    /* Keep allocation/free accounting correct even under memory pressure
     * by forwarding uncached entries individually if the buffer is absent. */
    if (!remaining) {
        int result=1;
        for (int i=0;i<count;i++) {
            unsigned long p=pixels[i],index=p&255;
            if (p==palette_pixels[index] && palette_references[index]) palette_references[index]--;
            else result=original_free_colors(display,colormap,&pixels[i],1,planes);
        }
        return result;
    }
    int retained=0;
    for (int i=0;i<count;i++) {
        unsigned long p=pixels[i],index=p&255;
        if (p==palette_pixels[index] && palette_references[index]) palette_references[index]--;
        else remaining[retained++]=p;
    }
    int result=original_free_colors(display,colormap,remaining,retained,planes);
    free(remaining);
    return result;
}

int XCloseDisplay(Display *display)
{
    pthread_once(&once,initialize);
    if (!original_close) { fputs("Adsorption X11 transport cannot resolve XCloseDisplay\n",stderr); abort(); }
    for (unsigned i=0;i<256;i++) if (handlers[i].display==display) handlers[i].token=NULL;
    if (empty_handler_display==display) empty_handler_display=NULL;
    if (deferred_display==display) {deferred_display=NULL;deferred_syncs=0;}
    if (palette_display==display) {
        palette_display=NULL;palette_state=0;
        memset(palette_references,0,sizeof palette_references);
    }
    return original_close(display);
}

typedef struct { XRectangle box; uint32_t color; } Run;
static int by_color(const void *a,const void *b)
{
    uint32_t x=((const Run *)a)->color,y=((const Run *)b)->color;
    return (x>y)-(x<y);
}

static uint32_t pixel(XImage *image,int x,int y)
{
    uint32_t value;
    memcpy(&value,image->data+(size_t)y*image->bytes_per_line+(size_t)x*4,4);
    return image->depth==24 ? value&0xffffffu : value;
}

int XPutImage(Display *display,Drawable drawable,GC gc,XImage *image,
              int sx,int sy,int dx,int dy,unsigned width,unsigned height)
{
    pthread_once(&once,initialize);
    if (!original_put) { fputs("Adsorption X11 transport cannot resolve XPutImage\n",stderr); abort(); }
    if (!create_gc || !copy_gc || !set_color || !fill_rects || !free_gc || !image ||
        image->format!=ZPixmap || (image->depth!=24 && image->depth!=32) ||
        image->bits_per_pixel!=32 || image->byte_order!=LSBFirst || ImageByteOrder(display)!=LSBFirst ||
        image->xoffset || sx<0 || sy<0 || width<64 || height<32 || width>4096 || height>4096 ||
        width>(unsigned)image->width || height>(unsigned)image->height ||
        (unsigned)sx>(unsigned)image->width-width || (unsigned)sy>(unsigned)image->height-height ||
        image->bytes_per_line<(int64_t)image->width*4 ||
        dx<-32768 || dy<-32768 || dx+(int64_t)width>32767 || dy+(int64_t)height>32767 ||
        !enabled(display))
        return original_put(display,drawable,gc,image,sx,sy,dx,dy,width,height);

    uint64_t length=(uint64_t)width*height*4;
    unsigned limit=length/24>524288 ? 524288 : (unsigned)(length/24);
    unsigned capacity=limit<1024 ? limit : 1024,count=0,previous_count=0;
    Run *runs=malloc((size_t)capacity*sizeof(*runs));
    unsigned *previous=malloc((size_t)width*sizeof(*previous));
    unsigned *current=malloc((size_t)width*sizeof(*current));
    if (!runs || !previous || !current) goto fallback;
    for (unsigned row=0;row<height;row++) {
        unsigned start=0,index=0,current_count=0;
        while (start<width) {
            uint32_t color=pixel(image,sx+(int)start,sy+(int)row);
            unsigned end=start+1;
            while (end<width && pixel(image,sx+(int)end,sy+(int)row)==color) end++;
            while (index<previous_count && runs[previous[index]].box.x<dx+(int)start) index++;
            unsigned selected=count;
            if (index<previous_count) {
                Run *old=&runs[previous[index]];
                if (old->box.x==dx+(int)start && old->box.width==end-start && old->color==color) {
                    selected=previous[index];old->box.height++;
                }
            }
            if (selected==count) {
                if (count==limit) goto fallback;
                if (count==capacity) {
                    unsigned next=capacity*2;if (next>limit) next=limit;
                    Run *grown=realloc(runs,(size_t)next*sizeof(*runs));
                    if (!grown) goto fallback;
                    runs=grown;capacity=next;
                }
                runs[count++]=(Run){{(short)(dx+start),(short)(dy+row),(unsigned short)(end-start),1},color};
            }
            current[current_count++]=selected;start=end;
        }
        unsigned *swap=previous;previous=current;current=swap;previous_count=current_count;
    }
    qsort(runs,count,sizeof(*runs),by_color);
    unsigned groups=0;
    for (unsigned i=0;i<count;i++) if (!i || runs[i].color!=runs[i-1].color) groups++;
    uint64_t estimate=(uint64_t)count*8+(uint64_t)groups*36+64;
    if (estimate>length*2/3) goto fallback;

    GC private_gc=create_gc(display,drawable,0,NULL);
    if (!private_gc) goto fallback;
    copy_gc(display,gc,GCFunction|GCPlaneMask|GCSubwindowMode|GCClipXOrigin|GCClipYOrigin|GCClipMask,private_gc);
    XRectangle rectangles[4096];
    for (unsigned i=0;i<count;) {
        uint32_t color=runs[i].color;
        set_color(display,private_gc,color);
        do {
            unsigned number=0;
            while (i<count && runs[i].color==color && number<4096) rectangles[number++]=runs[i++].box;
            fill_rects(display,drawable,private_gc,rectangles,(int)number);
        } while (i<count && runs[i].color==color);
    }
    free_gc(display,private_gc);
    free(runs);free(previous);free(current);
    if (getenv("ADSORPTION_X11_RASTER_STATS"))
        fprintf(stderr,"ADSORB_X11 source=%llu estimated=%llu rectangles=%u depth=%d\n",
                (unsigned long long)length,(unsigned long long)estimate,count,image->depth);
    return 0;

fallback:
    free(runs);free(previous);free(current);
    return original_put(display,drawable,gc,image,sx,sy,dx,dy,width,height);
}
