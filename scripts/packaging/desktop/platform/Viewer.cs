using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

class Viewer : Form {
    readonly WebView2 web = new WebView2 { Dock = DockStyle.Fill };
    bool ready, checking;

    [STAThread]
    static int Main(string[] args) {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        var window = new Viewer();
        window.Shown += async (sender, e) => {
            try {
                var url = new Uri(args[0]);
                var storage = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                                           "OptoMech", "WebView2");
                await window.web.EnsureCoreWebView2Async(await CoreWebView2Environment.CreateAsync(null, storage));
                var core = window.web.CoreWebView2;
                core.Settings.AreHostObjectsAllowed = false;
                core.Settings.IsWebMessageEnabled = false;
                core.NewWindowRequested += (s, request) => {
                    request.Handled = true;
                    OpenExternal(new Uri(request.Uri));
                };
                core.NavigationStarting += (s, request) => {
                    var destination = new Uri(request.Uri);
                    if (destination.GetLeftPart(UriPartial.Authority) != url.GetLeftPart(UriPartial.Authority)
                        && destination.Scheme != "blob") {
                        request.Cancel = true;
                        OpenExternal(destination);
                    }
                };
                core.NavigationCompleted += async (s, navigation) => {
                    if (window.ready) return;
                    try {
                        window.ready = navigation.IsSuccess && await core.ExecuteScriptAsync(
                            "!!document.getElementById('library') && !!HTMLElement.prototype.hidePopover && !!document.createElement('canvas').getContext('webgl2')") == "true";
                    } catch (Exception) { window.ready = false; }
                    if (!window.ready) window.Close();
                };
                core.Navigate(url.AbsoluteUri);
            } catch (Exception) { window.Close(); }
        };
        Application.Run(window);
        return window.ready ? 0 : 1;
    }

    static void OpenExternal(Uri url) {
        if (url.Scheme == "https" || url.Scheme == "http")
            Process.Start(new ProcessStartInfo(url.AbsoluteUri) { UseShellExecute = true });
    }

    Viewer() {
        Text = "OptoMech";
        Icon = System.Drawing.Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        Size = new Size(1360, 900);
        StartPosition = FormStartPosition.CenterScreen;
        Controls.Add(web);
    }

    protected override async void OnFormClosing(FormClosingEventArgs e) {
        if (!ready || e.CloseReason != CloseReason.UserClosing) return;
        e.Cancel = true;
        if (checking) return;
        checking = true;
        bool clean = false;
        try {
            clean = await web.ExecuteScriptAsync(
                "Array.from(window.frames).some(w => w.__viewer?.dirty() || w.__viewer?.saving())") == "false";
        } catch (Exception) { }
        if (clean || MessageBox.Show("Unsaved edits may be lost. Quit OptoMech?", Text,
            MessageBoxButtons.OKCancel, MessageBoxIcon.Warning, MessageBoxDefaultButton.Button2) == DialogResult.OK)
            Application.Exit();
        checking = false;
    }
}
