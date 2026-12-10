/* Invisible, task-owned pixmaps: compare native and accelerated pixels. */
#define _POSIX_C_SOURCE 200809L
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>

typedef int (*Put)(Display *,Drawable,GC,XImage *,int,int,int,int,unsigned,unsigned);
typedef Status (*Allocate)(Display *,Colormap,XColor *);
typedef int (*FreeColors)(Display *,Colormap,unsigned long *,int,unsigned long);
int main(int argc,char **argv)
{
    if (argc!=2) return 2;
    Display *d=XOpenDisplay(NULL);if (!d) return 3;
    void *library=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if (!library) {fputs(dlerror(),stderr);return 4;}
    Put accelerated;*(void **)(&accelerated)=dlsym(library,"XPutImage");if (!accelerated) return 5;
    Allocate allocate;*(void **)(&allocate)=dlsym(library,"XAllocColor");if (!allocate) return 5;
    FreeColors release;*(void **)(&release)=dlsym(library,"XFreeColors");if (!release) return 5;
    char owner[32];snprintf(owner,sizeof owner,"%ld",(long)getpid());setenv("ADSORPTION_X11_GUI_PID",owner,1);
    unsigned checked=0;
    unsigned palette_checked=0;
    for (unsigned i=0;i<272;i++) {
        unsigned short value=(i%256)*257;
        XColor a={0,value,value,value,DoRed|DoGreen|DoBlue,0};
        if (i>=256) {a.red=i*127;a.green=i*83;a.blue=i*51;}
        XColor b=a;
        Colormap map=DefaultColormap(d,DefaultScreen(d));
        if (XAllocColor(d,map,&a)!=allocate(d,map,&b) || a.pixel!=b.pixel ||
            a.red!=b.red || a.green!=b.green || a.blue!=b.blue || a.flags!=b.flags) {
            fprintf(stderr,"palette mismatch index=%u\n",i);return 11;
        }
        XFreeColors(d,map,&a.pixel,1,0);release(d,map,&b.pixel,1,0);
        palette_checked++;
    }
    for (unsigned depth_index=0;depth_index<2;depth_index++) {
        unsigned depth=depth_index ? 32 : 24;
        for (unsigned mode=0;mode<16;mode++) {
            unsigned width=160,height=120;
            XImage *image=XCreateImage(d,DefaultVisual(d,DefaultScreen(d)),depth,ZPixmap,0,NULL,width,height,32,0);
            if (!image) return 6;
            image->data=calloc(height,image->bytes_per_line);if (!image->data) return 7;
            for (unsigned y=0;y<height;y++) for (unsigned x=0;x<width;x++) {
                uint32_t color=(mode&8) ? (x*76543u+y*234569u) : ((x/25+y/19)%3)*0x445566u;
                if (depth==32) color|=(x/40)*0x55000000u;
                XPutPixel(image,x,y,color);
            }
            Pixmap a=XCreatePixmap(d,DefaultRootWindow(d),200,150,depth),b=XCreatePixmap(d,DefaultRootWindow(d),200,150,depth);
            GC ga=XCreateGC(d,a,0,NULL),gb=XCreateGC(d,b,0,NULL);
            XSetForeground(d,ga,0x12345678);XSetForeground(d,gb,0x12345678);
            XFillRectangle(d,a,ga,0,0,200,150);XFillRectangle(d,b,gb,0,0,200,150);
            int operation=(mode&1) ? GXxor : GXcopy;
            XSetFunction(d,ga,operation);XSetFunction(d,gb,operation);
            unsigned long mask=(mode&2) ? 0x00ff00ffu : AllPlanes;
            XSetPlaneMask(d,ga,mask);XSetPlaneMask(d,gb,mask);
            /* Non-solid GC fill style must not affect PutImage replacement. */
            XSetFillStyle(d,ga,FillOpaqueStippled);XSetFillStyle(d,gb,FillOpaqueStippled);
            if (mode&4) {
                XRectangle clip={20,15,100,70};
                XSetClipRectangles(d,ga,3,4,&clip,1,Unsorted);
                XSetClipRectangles(d,gb,3,4,&clip,1,Unsorted);
            }
            int native_status=XPutImage(d,a,ga,image,3,5,-4,7,140,100);
            int optimized_status=accelerated(d,b,gb,image,3,5,-4,7,140,100);
            if (native_status!=optimized_status) return 8;
            XImage *ia=XGetImage(d,a,0,0,200,150,AllPlanes,ZPixmap);
            XImage *ib=XGetImage(d,b,0,0,200,150,AllPlanes,ZPixmap);
            if (!ia || !ib) return 9;
            for (unsigned y=0;y<150;y++) for (unsigned x=0;x<200;x++)
                if (XGetPixel(ia,x,y)!=XGetPixel(ib,x,y)) {fprintf(stderr,"pixel mismatch depth=%u mode=%u x=%u y=%u\n",depth,mode,x,y);return 10;}
            XDestroyImage(ia);XDestroyImage(ib);XDestroyImage(image);
            XFreeGC(d,ga);XFreeGC(d,gb);XFreePixmap(d,a);XFreePixmap(d,b);checked++;
        }
    }
    XCloseDisplay(d);dlclose(library);
    printf("{\"pixel_cases\":%u,\"palette_cases\":%u}\n",checked,palette_checked);return 0;
}
