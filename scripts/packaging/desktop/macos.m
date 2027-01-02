// AppKit owns the main thread. The workspace server can also stop us via /api/quit.
#import <AppKit/AppKit.h>
#import <WebKit/WebKit.h>

static void stopLoop(void) {
    [NSApp stop:nil];
    [NSApp postEvent:[NSEvent otherEventWithType:NSEventTypeApplicationDefined
        location:NSZeroPoint modifierFlags:0 timestamp:0 windowNumber:0 context:nil
        subtype:0 data1:0 data2:0] atStart:YES];
}

void stop_viewer(void) {
    dispatch_async(dispatch_get_main_queue(), ^{ stopLoop(); });
}

static NSString *reopenName(int port) {
    return [NSString stringWithFormat:@"org.optomech.viewer.reopen.%d", port];
}

void reopen_viewer(int port) {
    @autoreleasepool {
        [NSDistributedNotificationCenter.defaultCenter postNotificationName:reopenName(port)
            object:nil userInfo:nil deliverImmediately:YES];
    }
}

@interface Viewer : NSObject <NSApplicationDelegate, NSWindowDelegate, WKNavigationDelegate, WKUIDelegate, WKDownloadDelegate>
@property(strong) NSURL *address;
@property(strong) NSStatusItem *item;
@property(strong) NSWindow *window;
@property(strong) WKWebView *web;
@property BOOL native;
@property BOOL checking;
@property(strong) NSMapTable *replacements;
@end

@implementation Viewer
- (void)openBrowser:(id)sender {
    [NSWorkspace.sharedWorkspace openURL:self.address];
}

- (void)openWorkspace:(id)sender {
    if (!self.native) {
        [self openBrowser:nil];
        return;
    }
    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
}

- (BOOL)applicationShouldHandleReopen:(NSApplication *)app hasVisibleWindows:(BOOL)visible {
    [self openWorkspace:nil];
    return YES;
}

- (void)requestQuit:(id)sender {
    if (!self.native) { stopLoop(); return; }
    if (self.checking) return;
    self.checking = YES;
    [self.web evaluateJavaScript:
        @"Array.from(window.frames).some(w => w.__viewer?.dirty() || w.__viewer?.saving())"
        completionHandler:^(id result, NSError *error) {
            self.checking = NO;
            if (error || [result boolValue]) {
                NSAlert *alert = [NSAlert new];
                alert.messageText = @"Quit OptoMech?";
                alert.informativeText = @"Unsaved edits may be lost. Finish saving before quitting.";
                [alert addButtonWithTitle:@"Cancel"];
                [alert addButtonWithTitle:@"Quit Anyway"];
                if ([alert runModal] != NSAlertSecondButtonReturn) return;
            }
            stopLoop();
        }];
}

- (BOOL)windowShouldClose:(NSWindow *)sender {
    [self requestQuit:nil];
    return NO;
}

- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication *)app {
    [self requestQuit:nil];
    return NSTerminateCancel;
}

- (void)fallback {
    if (!self.native) return;
    NSLog(@"OptoMech webview unavailable. Opening browser.");
    self.native = NO;
    [self.window orderOut:nil];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
    [self openBrowser:nil];
}

- (void)webView:(WKWebView *)webView didFinishNavigation:(WKNavigation *)navigation {
    [webView evaluateJavaScript:@"!!document.createElement('canvas').getContext('webgl2') && !!document.getElementById('library') && !!HTMLElement.prototype.hidePopover"
        completionHandler:^(id result, NSError *error) {
            if (error || ![result boolValue]) [self fallback];
            else fprintf(stderr, "OptoMech desktop workspace loaded with WebGL 2\n");
        }];
}

- (void)webView:(WKWebView *)webView didFailProvisionalNavigation:(WKNavigation *)navigation withError:(NSError *)error {
    if (error.code != NSURLErrorCancelled && !webView.URL) [self fallback];
}

- (void)webView:(WKWebView *)webView decidePolicyForNavigationAction:(WKNavigationAction *)action
    decisionHandler:(void (^)(WKNavigationActionPolicy))decide {
    NSURL *url = action.request.URL;
    if (@available(macOS 11.3, *)) {
        if (action.shouldPerformDownload) { decide(WKNavigationActionPolicyDownload); return; }
    }
    BOOL local = [url.scheme isEqual:self.address.scheme] && [url.host isEqual:self.address.host]
        && [url.port isEqual:self.address.port];
    if (!action.targetFrame || (!local && action.targetFrame.mainFrame)) {
        if ([url.scheme isEqual:@"https"] || [url.scheme isEqual:@"http"])
            [NSWorkspace.sharedWorkspace openURL:url];
        decide(WKNavigationActionPolicyCancel);
    } else decide(WKNavigationActionPolicyAllow);
}

- (void)webView:(WKWebView *)webView navigationAction:(WKNavigationAction *)action
    didBecomeDownload:(WKDownload *)download API_AVAILABLE(macos(11.3)) {
    download.delegate = self;
}

- (void)webView:(WKWebView *)webView decidePolicyForNavigationResponse:(WKNavigationResponse *)response
    decisionHandler:(void (^)(WKNavigationResponsePolicy))decide {
    if (@available(macOS 11.3, *)) {
        NSHTTPURLResponse *http = (NSHTTPURLResponse *)response.response;
        if (!response.canShowMIMEType || ([http isKindOfClass:NSHTTPURLResponse.class] &&
            [[[http valueForHTTPHeaderField:@"Content-Disposition"] lowercaseString] hasPrefix:@"attachment"])) {
            decide(WKNavigationResponsePolicyDownload);
            return;
        }
    }
    decide(WKNavigationResponsePolicyAllow);
}

- (void)webView:(WKWebView *)webView navigationResponse:(WKNavigationResponse *)response
    didBecomeDownload:(WKDownload *)download API_AVAILABLE(macos(11.3)) {
    download.delegate = self;
}

- (void)download:(WKDownload *)download decideDestinationUsingResponse:(NSURLResponse *)response
    suggestedFilename:(NSString *)name completionHandler:(void (^)(NSURL *))complete API_AVAILABLE(macos(11.3)) {
    NSSavePanel *panel = NSSavePanel.savePanel;
    panel.nameFieldStringValue = name.lastPathComponent;
    [panel beginSheetModalForWindow:self.window completionHandler:^(NSModalResponse result) {
        if (result != NSModalResponseOK) { complete(nil); return; }
        NSURL *target = panel.URL;
        if (![NSFileManager.defaultManager fileExistsAtPath:target.path]) { complete(target); return; }
        // WebKit requires a new file. Keep the confirmed original until the export succeeds.
        NSURL *temporary = [target.URLByDeletingLastPathComponent URLByAppendingPathComponent:
            [@".optomech-" stringByAppendingString:NSUUID.UUID.UUIDString]];
        if (!self.replacements) self.replacements = NSMapTable.weakToStrongObjectsMapTable;
        [self.replacements setObject:@[temporary, target] forKey:download];
        complete(temporary);
    }];
}

- (void)downloadDidFinish:(WKDownload *)download API_AVAILABLE(macos(11.3)) {
    NSArray *paths = [self.replacements objectForKey:download];
    if (!paths) return;
    [self.replacements removeObjectForKey:download];
    NSError *error = nil;
    if (![NSFileManager.defaultManager replaceItemAtURL:paths[1] withItemAtURL:paths[0]
        backupItemName:nil options:0 resultingItemURL:NULL error:&error]) {
        [NSFileManager.defaultManager removeItemAtURL:paths[0] error:NULL];
        [NSApp presentError:error];
    }
}

- (void)download:(WKDownload *)download didFailWithError:(NSError *)error resumeData:(NSData *)data API_AVAILABLE(macos(11.3)) {
    NSArray *paths = [self.replacements objectForKey:download];
    if (paths) {
        [self.replacements removeObjectForKey:download];
        [NSFileManager.defaultManager removeItemAtURL:paths[0] error:NULL];
    }
    if (error.code != NSURLErrorCancelled) [NSApp presentError:error];
}

- (void)webView:(WKWebView *)webView runOpenPanelWithParameters:(WKOpenPanelParameters *)params
    initiatedByFrame:(WKFrameInfo *)frame completionHandler:(void (^)(NSArray<NSURL *> *))complete {
    NSOpenPanel *panel = NSOpenPanel.openPanel;
    panel.allowsMultipleSelection = params.allowsMultipleSelection;
    panel.canChooseDirectories = params.allowsDirectories;
    [panel beginSheetModalForWindow:self.window completionHandler:^(NSModalResponse result) {
        complete(result == NSModalResponseOK ? panel.URLs : nil);
    }];
}

- (void)webView:(WKWebView *)webView runJavaScriptAlertPanelWithMessage:(NSString *)message
    initiatedByFrame:(WKFrameInfo *)frame completionHandler:(void (^)(void))complete {
    NSAlert *alert = [NSAlert new];
    alert.messageText = message;
    [alert runModal];
    complete();
}

- (void)webView:(WKWebView *)webView runJavaScriptConfirmPanelWithMessage:(NSString *)message
    initiatedByFrame:(WKFrameInfo *)frame completionHandler:(void (^)(BOOL))complete {
    NSAlert *alert = [NSAlert new];
    alert.messageText = message;
    [alert addButtonWithTitle:@"OK"];
    [alert addButtonWithTitle:@"Cancel"];
    complete([alert runModal] == NSAlertFirstButtonReturn);
}

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    self.item = [NSStatusBar.systemStatusBar statusItemWithLength:NSVariableStatusItemLength];
    NSStatusBarButton *button = self.item.button;
    button.toolTip = [@"OptoMech — " stringByAppendingString:self.address.absoluteString];
    button.image = [NSImage imageWithSystemSymbolName:@"scope" accessibilityDescription:@"OptoMech"];
    if (!button.image) button.title = @"OptoMech";

    NSMenu *menu = [[NSMenu alloc] initWithTitle:@"OptoMech"];
    [menu addItemWithTitle:@"Open OptoMech" action:@selector(openWorkspace:) keyEquivalent:@""].target = self;
    [menu addItemWithTitle:@"Open in Browser" action:@selector(openBrowser:) keyEquivalent:@"b"].target = self;
    [menu addItem:NSMenuItem.separatorItem];
    [menu addItemWithTitle:@"Quit OptoMech" action:@selector(requestQuit:) keyEquivalent:@"q"].target = self;
    self.item.menu = menu;
    [NSDistributedNotificationCenter.defaultCenter addObserver:self selector:@selector(openWorkspace:)
        name:reopenName(self.address.port.intValue) object:nil];
    if (!self.native) return;
    if (@available(macOS 11.3, *)) {} else { [self fallback]; return; }

    NSMenu *bar = [NSMenu new];
    [bar addItem:[NSMenuItem new]];
    bar.itemArray.firstObject.submenu = [menu copy];
    NSMenu *edit = [[NSMenu alloc] initWithTitle:@"Edit"];
    [bar addItem:[NSMenuItem new]];
    bar.itemArray.lastObject.submenu = edit;
    [edit addItemWithTitle:@"Undo" action:@selector(undo:) keyEquivalent:@"z"];
    [edit addItemWithTitle:@"Redo" action:@selector(redo:) keyEquivalent:@"Z"];
    [edit addItem:NSMenuItem.separatorItem];
    [edit addItemWithTitle:@"Cut" action:@selector(cut:) keyEquivalent:@"x"];
    [edit addItemWithTitle:@"Copy" action:@selector(copy:) keyEquivalent:@"c"];
    [edit addItemWithTitle:@"Paste" action:@selector(paste:) keyEquivalent:@"v"];
    [edit addItemWithTitle:@"Select All" action:@selector(selectAll:) keyEquivalent:@"a"];
    NSMenu *window = [[NSMenu alloc] initWithTitle:@"Window"];
    [bar addItem:[NSMenuItem new]];
    bar.itemArray.lastObject.submenu = window;
    [window addItemWithTitle:@"Minimize" action:@selector(performMiniaturize:) keyEquivalent:@"m"];
    [window addItemWithTitle:@"Close" action:@selector(performClose:) keyEquivalent:@"w"];
    NSApp.mainMenu = bar;
    NSRect screen = NSScreen.mainScreen.visibleFrame;
    self.window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0,0,MIN(1440,screen.size.width*.94),MIN(960,screen.size.height*.9))
        styleMask:NSWindowStyleMaskTitled|NSWindowStyleMaskClosable|NSWindowStyleMaskMiniaturizable|NSWindowStyleMaskResizable
        backing:NSBackingStoreBuffered defer:NO];
    self.window.title = @"OptoMech";
    self.window.delegate = self;
    self.window.releasedWhenClosed = NO;
    [self.window center];
    [self.window setFrameAutosaveName:@"OptoMech Workspace"];
    self.web = [[WKWebView alloc] initWithFrame:self.window.contentView.bounds configuration:[WKWebViewConfiguration new]];
    self.web.navigationDelegate = self;
    self.web.UIDelegate = self;
    self.window.contentView = self.web;
    [self.web loadRequest:[NSURLRequest requestWithURL:self.address]];
    [self openWorkspace:nil];
}
@end

void run_viewer(const char *address, int native) {
    @autoreleasepool {
        NSApplication *app = NSApplication.sharedApplication;
        [app setActivationPolicy:native ? NSApplicationActivationPolicyRegular : NSApplicationActivationPolicyAccessory];
        Viewer *viewer = [Viewer new];
        viewer.native = native;
        viewer.address = [NSURL URLWithString:[NSString stringWithUTF8String:address]];
        app.delegate = viewer;
        [app run];
        [NSDistributedNotificationCenter.defaultCenter removeObserver:viewer];
        if (viewer.item) [NSStatusBar.systemStatusBar removeStatusItem:viewer.item];
        [viewer.window orderOut:nil];
        app.delegate = nil;
    }
}
