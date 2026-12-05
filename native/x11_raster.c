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

static void initialize(void)
{
    void *library = dlopen("libX11.so.6",RTLD_LAZY|RTLD_LOCAL);
    if (!library) return;
#define LOAD(variable,name) *(void **)(&variable) = dlsym(library,name)
    LOAD(original_put,"XPutImage"); LOAD(create_gc,"XCreateGC");
    LOAD(copy_gc,"XCopyGC"); LOAD(set_color,"XSetForeground");
    LOAD(fill_rects,"XFillRectangles"); LOAD(free_gc,"XFreeGC");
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
