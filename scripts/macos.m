// AppKit owns the main thread. The HTTP server can also stop us via /api/quit.
#import <AppKit/AppKit.h>

static void stopLoop(void) {
    [NSApp stop:nil];
    // stop: takes effect after the next event, even when called from dispatch.
    [NSApp postEvent:[NSEvent otherEventWithType:NSEventTypeApplicationDefined
        location:NSZeroPoint modifierFlags:0 timestamp:0 windowNumber:0 context:nil
        subtype:0 data1:0 data2:0] atStart:YES];
}

void stop_viewer(void) {
    dispatch_async(dispatch_get_main_queue(), ^{ stopLoop(); });
}

@interface Viewer : NSObject <NSApplicationDelegate>
@property(copy) NSString *address;
@property(strong) NSStatusItem *item;
@end

@implementation Viewer
- (void)openWorkspace:(id)sender {
    // A distinct URL keeps browsers from just focusing the existing tab.
    NSString *url = [NSString stringWithFormat:@"%@/?tab=%@", self.address, NSUUID.UUID.UUIDString];
    [NSWorkspace.sharedWorkspace openURL:[NSURL URLWithString:url]];
}

- (BOOL)applicationShouldHandleReopen:(NSApplication *)app hasVisibleWindows:(BOOL)visible {
    [self openWorkspace:nil];
    return YES;
}

- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication *)app {
    stopLoop();
    return NSTerminateCancel; // Return to Python to shut down the listener and release the lock.
}

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    self.item = [NSStatusBar.systemStatusBar statusItemWithLength:NSVariableStatusItemLength];
    NSStatusBarButton *button = self.item.button;
    button.toolTip = [@"OptoMech — " stringByAppendingString:self.address];
    NSImage *icon = [NSImage imageWithSystemSymbolName:@"scope" accessibilityDescription:@"OptoMech"];
    if (icon) button.image = icon;
    else button.title = @"OptoMech";

    NSMenu *menu = [[NSMenu alloc] initWithTitle:@"OptoMech"];
    [menu addItemWithTitle:@"Open OptoMech" action:@selector(openWorkspace:) keyEquivalent:@""].target = self;
    [menu addItem:NSMenuItem.separatorItem];
    [menu addItemWithTitle:@"Quit OptoMech" action:@selector(terminate:) keyEquivalent:@"q"].target = NSApp;
    self.item.menu = menu;
}
@end

void run_viewer(const char *address) {
    @autoreleasepool {
        NSApplication *app = NSApplication.sharedApplication;
        [app setActivationPolicy:NSApplicationActivationPolicyAccessory];
        Viewer *viewer = [Viewer new];
        viewer.address = [NSString stringWithUTF8String:address];
        app.delegate = viewer;
        [app run];
        if (viewer.item) [NSStatusBar.systemStatusBar removeStatusItem:viewer.item];
        app.delegate = nil;
    }
}
