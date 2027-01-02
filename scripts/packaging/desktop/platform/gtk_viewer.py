"""Run with the host's Python so GTK, WebKit and their plugins stay together."""

import sys
import webbrowser

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("WebKit2", "4.1")
from gi.repository import Gtk, WebKit2

window = Gtk.Window(title="OptoMech")
window.set_default_size(1360, 900)
view = WebKit2.WebView()
view.get_settings().set_enable_webgl(True)
window.add(view)
ready = False


def loaded(view, event):
    if event != WebKit2.LoadEvent.FINISHED or ready:
        return

    def checked(view, result):
        global ready
        try:
            ready = view.run_javascript_finish(result).get_js_value().to_boolean()
        finally:
            if not ready:
                Gtk.main_quit()

    view.run_javascript("!!document.getElementById('library') && !!HTMLElement.prototype.hidePopover && !!document.createElement('canvas').getContext('webgl2')",
                        None, checked)


def close(window, event):
    def checked(view, result):
        try:
            if not view.run_javascript_finish(result).get_js_value().to_boolean():
                Gtk.main_quit()
                return
        except Exception:
            pass
        dialog = Gtk.MessageDialog(transient_for=window, modal=True, buttons=Gtk.ButtonsType.OK_CANCEL,
                                   text="Unsaved edits may be lost. Quit OptoMech?")
        dialog.set_default_response(Gtk.ResponseType.CANCEL)
        if dialog.run() == Gtk.ResponseType.OK:
            Gtk.main_quit()
        dialog.destroy()

    view.run_javascript("Array.from(window.frames).some(w => w.__viewer?.dirty() || w.__viewer?.saving())",
                        None, checked)
    return True


def download_started(context, download):
    def destination(download, suggested):
        dialog = Gtk.FileChooserNative.new("Save As", window, Gtk.FileChooserAction.SAVE, "Save", "Cancel")
        dialog.set_current_name(suggested)
        dialog.set_do_overwrite_confirmation(True)
        if dialog.run() == Gtk.ResponseType.ACCEPT:
            download.set_allow_overwrite(True)
            download.set_destination(dialog.get_uri())
        else:
            download.cancel()
        dialog.destroy()
        return True

    download.connect("decide-destination", destination)


def popup(view, action):
    uri = action.get_request().get_uri()
    if uri.startswith(("http://", "https://")):
        webbrowser.open(uri)


view.connect("create", popup)
view.get_context().connect("download-started", download_started)
view.connect("load-changed", loaded)
window.connect("delete-event", close)
view.load_uri(sys.argv[1])
window.show_all()
Gtk.main()
sys.exit(0 if ready else 1)
