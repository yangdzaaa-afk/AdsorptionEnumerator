/* Inline WKWebView for the existing Tk toplevel. All entry points use the main thread.
 * TkMacOSXGetRootControl is a Tk platform-stub API, returning the drawable's NSView.
 * No application, window or second event loop is created here.
 */
#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>
#import <dlfcn.h>

@interface AEInlineEditor : NSObject <WKNavigationDelegate, WKUIDelegate, WKDownloadDelegate>
@property(strong) WKWebView *web;
@property(strong) NSURL *origin;
@property(strong) NSMutableSet *downloads;
@end
@implementation AEInlineEditor
- (void)webView:(WKWebView *)web decidePolicyForNavigationAction:(WKNavigationAction *)action
 decisionHandler:(void (^)(WKNavigationActionPolicy))decision {
    NSURL *url = action.request.URL;
    BOOL local = [url.host isEqual:self.origin.host] && [url.port isEqual:self.origin.port] &&
                 [url.scheme isEqual:self.origin.scheme];
    if (action.shouldPerformDownload) { decision(WKNavigationActionPolicyDownload); return; }
    decision(local || [url.scheme isEqual:@"blob"] || [url.scheme isEqual:@"data"] ||
             [url.absoluteString isEqual:@"about:blank"] ? WKNavigationActionPolicyAllow : WKNavigationActionPolicyCancel);
}
- (void)webView:(WKWebView *)web navigationAction:(WKNavigationAction *)action didBecomeDownload:(WKDownload *)download {
    download.delegate = self;
    [self.downloads addObject:download];
}
- (void)download:(WKDownload *)download decideDestinationUsingResponse:(NSURLResponse *)response
 suggestedFilename:(NSString *)name completionHandler:(void (^)(NSURL *))completion {
    NSSavePanel *panel = [NSSavePanel savePanel];
    panel.nameFieldStringValue = name.lastPathComponent;
    [panel beginSheetModalForWindow:self.web.window completionHandler:^(NSModalResponse result) {
        completion(result == NSModalResponseOK ? panel.URL : nil);
    }];
}
- (void)downloadDidFinish:(WKDownload *)download { [self.downloads removeObject:download]; }
- (void)download:(WKDownload *)download didFailWithError:(NSError *)error resumeData:(NSData *)data {
    [self.downloads removeObject:download];
}
- (void)webView:(WKWebView *)web runOpenPanelWithParameters:(WKOpenPanelParameters *)parameters
 initiatedByFrame:(WKFrameInfo *)frame completionHandler:(void (^)(NSArray<NSURL *> *))completion {
    NSOpenPanel *panel = [NSOpenPanel openPanel];
    panel.allowsMultipleSelection = parameters.allowsMultipleSelection;
    panel.canChooseDirectories = parameters.allowsDirectories;
    [panel beginSheetModalForWindow:self.web.window completionHandler:^(NSModalResponse result) {
        completion(result == NSModalResponseOK ? panel.URLs : nil);
    }];
}
- (void)webView:(WKWebView *)web runJavaScriptAlertPanelWithMessage:(NSString *)message
 initiatedByFrame:(WKFrameInfo *)frame completionHandler:(void (^)(void))completion {
    NSAlert *alert = [NSAlert new]; alert.messageText = message;
    [alert beginSheetModalForWindow:self.web.window completionHandler:^(NSModalResponse result) { completion(); }];
}
- (void)webView:(WKWebView *)web runJavaScriptConfirmPanelWithMessage:(NSString *)message
 initiatedByFrame:(WKFrameInfo *)frame completionHandler:(void (^)(BOOL))completion {
    NSAlert *alert = [NSAlert new]; alert.messageText = message;
    [alert addButtonWithTitle:@"确定"]; [alert addButtonWithTitle:@"取消"];
    [alert beginSheetModalForWindow:self.web.window completionHandler:^(NSModalResponse result) {
        completion(result == NSAlertFirstButtonReturn);
    }];
}
@end

void *ae_web_create(void *viewPointer, const char *address) {
    if (![NSThread isMainThread] || !viewPointer || !address) return NULL;
    NSURL *url = [NSURL URLWithString:[NSString stringWithUTF8String:address]];
    if (![url.scheme isEqual:@"http"] || ![url.host isEqual:@"127.0.0.1"]) return NULL;
    NSView *parent = (__bridge NSView *)viewPointer;
    AEInlineEditor *editor = [AEInlineEditor new];
    editor.origin = url; editor.downloads = [NSMutableSet new];
    WKWebViewConfiguration *config = [WKWebViewConfiguration new];
    config.websiteDataStore = [WKWebsiteDataStore nonPersistentDataStore];
    editor.web = [[WKWebView alloc] initWithFrame:NSZeroRect configuration:config];
    editor.web.navigationDelegate = editor; editor.web.UIDelegate = editor;
    editor.web.hidden = YES;
    [parent addSubview:editor.web positioned:NSWindowAbove relativeTo:nil];
    [editor.web loadRequest:[NSURLRequest requestWithURL:url]];
    return (__bridge_retained void *)editor;
}
void ae_web_frame(void *handle, double x, double y, double width, double height, int visible) {
    if (![NSThread isMainThread] || !handle) return;
    AEInlineEditor *editor = (__bridge AEInlineEditor *)handle;
    NSView *parent = editor.web.superview;
    double bottom = parent.isFlipped ? y : parent.bounds.size.height - y - height;
    editor.web.frame = NSMakeRect(x, bottom, width, height);
    editor.web.hidden = !visible || width < 10 || height < 10;
}
void ae_web_eval(void *handle, const char *script) {
    if (![NSThread isMainThread] || !handle) return;
    AEInlineEditor *editor = (__bridge AEInlineEditor *)handle;
    [editor.web evaluateJavaScript:[NSString stringWithUTF8String:script] completionHandler:nil];
}
void ae_web_focus(void *handle) {
    if (![NSThread isMainThread] || !handle) return;
    AEInlineEditor *editor = (__bridge AEInlineEditor *)handle;
    [editor.web.window makeFirstResponder:editor.web];
}
void ae_web_destroy(void *handle) {
    if (![NSThread isMainThread] || !handle) return;
    AEInlineEditor *editor = (__bridge_transfer AEInlineEditor *)handle;
    [editor.web stopLoading]; [editor.web removeFromSuperview];
    editor.web.navigationDelegate = nil; editor.web.UIDelegate = nil;
}
void ae_web_snapshot(void *handle, const char *destination) {
    if (![NSThread isMainThread] || !handle) return;
    AEInlineEditor *editor = (__bridge AEInlineEditor *)handle;
    NSString *path = [NSString stringWithUTF8String:destination];
    [editor.web takeSnapshotWithConfiguration:nil completionHandler:^(NSImage *image, NSError *error) {
        if (image && !error) {
            // Capture our own Tk content and its actual inline WebKit surface.
            NSView *parent = editor.web.superview;
            NSRect bounds = parent.bounds;
            NSBitmapImageRep *base = [parent bitmapImageRepForCachingDisplayInRect:bounds];
            [parent cacheDisplayInRect:bounds toBitmapImageRep:base];
            NSImage *whole = [[NSImage alloc] initWithSize:bounds.size];
            [whole lockFocus];
            [base drawInRect:NSMakeRect(0, 0, bounds.size.width, bounds.size.height)];
            NSRect frame = editor.web.frame;
            if (parent.isFlipped) frame.origin.y = bounds.size.height - frame.origin.y - frame.size.height;
            [image drawInRect:frame];
            [whole unlockFocus];
            NSBitmapImageRep *bitmap = [NSBitmapImageRep imageRepWithData:whole.TIFFRepresentation];
            NSData *data = [bitmap representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
            [data writeToFile:path atomically:YES];
        }
    }];
}
