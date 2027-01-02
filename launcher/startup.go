package main

import (
	"fmt"
	"html"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sync/atomic"
	"time"
)

func browse(target string) error {
	switch runtime.GOOS {
	case "darwin":
		return exec.Command("/usr/bin/open", target).Run()
	case "windows":
		return exec.Command("rundll32.exe", "url.dll,FileProtocolHandler", target).Run()
	default:
		return exec.Command("xdg-open", target).Run()
	}
}

const header = `<!doctype html><meta charset="utf-8"><title>OptoMech</title>
<style>body{background:#0d1117;color:#edf2f9;font:16px system-ui;margin:20vh auto;max-width:480px;padding:24px}
h1{font-size:22px}p{color:#b9c7d9;overflow-wrap:anywhere}progress{width:100%;accent-color:#80caff}</style>
<h1>OptoMech</h1>`

func showError(err error) {
	file, e := os.CreateTemp("", "OptoMech-error-*.html")
	if e != nil {
		return
	}
	fmt.Fprint(file, header, "<p>Could not start the workspace.</p><p>", html.EscapeString(err.Error()),
		"</p><p>Check your connection and available storage, then reopen OptoMech.</p>")
	file.Close()
	path := filepath.ToSlash(file.Name())
	if runtime.GOOS == "windows" {
		path = "/" + path
	}
	browse((&url.URL{Scheme: "file", Path: path}).String())
}

type startup struct {
	server      *http.Server
	done, total atomic.Int64
	ready       atomic.Bool
}

func startPage() *startup {
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		return nil
	}
	page := &startup{}
	page.server = &http.Server{Handler: page, ReadHeaderTimeout: 5 * time.Second}
	go page.server.Serve(listener)
	if browse("http://"+listener.Addr().String()+"/") != nil {
		page.server.Close()
		return nil
	}
	return page
}

func (page *startup) progress(done, total int64) {
	page.total.Store(total)
	page.done.Store(done)
}

func (page *startup) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	if page.ready.Load() {
		fmt.Fprint(w, header, `<p>OptoMech is running. You can close this tab.</p>
<a style="color:#80caff" href="http://localhost:8765/">Open in browser</a>`)
		return
	}
	done, total := page.done.Load(), page.total.Load()
	fmt.Fprint(w, header, `<meta http-equiv="refresh" content="1">`)
	if total > 0 && done >= total {
		fmt.Fprint(w, "<p>Preparing your workspace…</p><progress></progress>")
	} else if total > 0 {
		fmt.Fprintf(w, "<p>Downloading the native engine and CAD tools · %d%%</p><progress value='%d' max='%d'></progress>", done*100/total, done, total)
	} else {
		fmt.Fprintf(w, "<p>Downloading the native engine and CAD tools · %d MB</p><progress></progress>", done>>20)
	}
	fmt.Fprint(w, "<p>This first launch needs an internet connection. Next time you can work offline.</p>")
}

func availablePort() bool {
	// An existing workspace needs the regular CLI's matching and reopen logic.
	l, err := net.Listen("tcp4", "127.0.0.1:8765")
	if err != nil {
		return false
	}
	l.Close()
	return true
}

func (page *startup) waitForWorkspace() {
	client := http.Client{Timeout: time.Second}
	for {
		resp, err := client.Get("http://127.0.0.1:8765/api/workspace")
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode == 200 {
				break
			}
		}
		time.Sleep(250 * time.Millisecond)
	}
	page.ready.Store(true)
	time.Sleep(60 * time.Second)
	page.server.Close()
}
