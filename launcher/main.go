// OptoMech's native entry point. Release builds pin a specific runtime by digest.
package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"time"
)

var source, digest string // set by the release builder with -ldflags
const maxBytes = 1024 << 20

func binary(dir string) string {
	switch runtime.GOOS {
	case "darwin":
		return filepath.Join(dir, "OptoMech.app", "Contents", "MacOS", "OptoMech")
	case "windows":
		return filepath.Join(dir, "OptoMech.exe")
	}
	return filepath.Join(dir, "OptoMech")
}

func installed(dir string) bool {
	info, err := os.Stat(binary(dir))
	return err == nil && info.Mode().IsRegular() && info.Size() > 0
}

func download(ctx context.Context, url, path, expected string, progress func(int64, int64)) error {
	client := http.Client{Timeout: 30 * time.Minute}
	req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
	if err != nil {
		return err
	}
	response, err := client.Do(req)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	if response.StatusCode != 200 {
		return fmt.Errorf("runtime download: %s", response.Status)
	}
	if response.ContentLength > maxBytes {
		return errors.New("runtime exceeds size limit")
	}
	file, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	hash := sha256.New()
	var received int64
	counter := func(chunk []byte) (int, error) {
		received += int64(len(chunk))
		if progress != nil {
			progress(received, response.ContentLength)
		}
		return len(chunk), nil
	}
	_, err = io.Copy(io.MultiWriter(file, hash, writeFunc(counter)), io.LimitReader(response.Body, maxBytes+1))
	closeErr := file.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	if received > maxBytes || hex.EncodeToString(hash.Sum(nil)) != expected {
		return errors.New("runtime verification failed. No files were installed")
	}
	return nil
}

type writeFunc func([]byte) (int, error)

func (f writeFunc) Write(data []byte) (int, error) { return f(data) }

func install(ctx context.Context, root, url, hash string, progress func(int64, int64)) (string, error) {
	if data, err := hex.DecodeString(hash); err != nil || len(data) != sha256.Size {
		return "", errors.New("this launcher has no valid runtime digest")
	}
	release := filepath.Join(root, hash)
	if installed(release) {
		return binary(release), nil
	}
	if err := os.MkdirAll(root, 0700); err != nil {
		return "", err
	}
	temp, err := os.MkdirTemp(root, ".install-")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(temp)
	asset := filepath.Join(temp, "runtime.zip")
	if err = download(ctx, url, asset, hash, progress); err != nil {
		return "", err
	}
	stage := filepath.Join(temp, "app")
	if err = os.Mkdir(stage, 0700); err != nil {
		return "", err
	}
	if runtime.GOOS == "darwin" {
		// ditto preserves the app's code signature, framework links and executable modes.
		if out, err := exec.Command("/usr/bin/ditto", "-x", "-k", asset, stage).CombinedOutput(); err != nil {
			return "", fmt.Errorf("unpacking OptoMech: %v %s", err, out)
		}
	} else {
		if err = os.Rename(asset, binary(stage)); err != nil {
			return "", err
		}
		if err = os.Chmod(binary(stage), 0700); err != nil {
			return "", err
		}
	}
	if !installed(stage) {
		return "", errors.New("the download contains no OptoMech executable")
	}
	// Only publish a complete installation. Another concurrent launch can win.
	if err = os.Rename(stage, release); err != nil && !installed(release) {
		return "", err
	}
	return binary(release), nil
}

func run() error {
	home, err := os.UserHomeDir()
	if err != nil {
		return err
	}
	root := filepath.Join(home, ".optomech", "runtimes")
	c, err := newChannel(root)
	if err != nil {
		return err
	}
	releases := c.cached()
	for i, r := range releases {
		if err = c.launch(r, os.Args[1:]); err == nil {
			return nil
		}
		// A new build that cannot start should not strand an offline user.
		// Never replay a user's CLI command or restart a long-running session.
		if i == len(releases)-1 || len(os.Args) > 1 || !errors.Is(err, errStartup) {
			return err
		}
		fmt.Fprintln(os.Stderr, "Trying previous OptoMech release:", err)
	}
	return err
}

var errStartup = errors.New("OptoMech failed to start")

func (c *channel) launch(current release, args []string) error {
	var page *startup
	if len(args) == 0 && !installed(filepath.Join(c.root, current.Digest)) && availablePort() {
		page = startPage()
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	executable, err := install(ctx, c.root, c.base+"runtime-"+current.Digest+".bin", current.Digest, func(done, total int64) {
		if page != nil {
			page.progress(done, total)
		}
	})
	if err != nil {
		return err
	}
	if page != nil {
		args = []string{"--no-browser"}
		go page.waitForWorkspace()
	}
	cmd := exec.Command(executable, args...)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	var notice string
	if dir, err := os.MkdirTemp("", "optomech-session-"); err == nil {
		defer os.RemoveAll(dir)
		notice = filepath.Join(dir, "update")
		cmd.Env = append(os.Environ(), "OPTOMECH_UPDATE_NOTICE="+notice)
	}
	started := time.Now()
	if err = cmd.Start(); err != nil {
		return fmt.Errorf("%w: %v", errStartup, err)
	}
	stopped := make(chan struct{})
	go func() { defer close(stopped); c.watch(ctx, current, notice) }()
	err = cmd.Wait()
	cancel()
	<-stopped
	if err != nil && time.Since(started) < 30*time.Second {
		return fmt.Errorf("%w: %v", errStartup, err)
	}
	return err
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		if len(os.Args) == 1 {
			showError(err)
		}
		os.Exit(1)
	}
}
