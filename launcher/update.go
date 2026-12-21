package main

import (
	"context"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"
)

// The public key stays fixed across releases. The private key stays with the publisher.
var updateKey, initialSequence string

const platform = runtime.GOOS + "-" + runtime.GOARCH
const maxManifest = 8 << 10

type release struct {
	Platform string
	Sequence int64
	Digest   string
}

type channel struct {
	root, dir, base string
	key             ed25519.PublicKey
	initial         release
}

func newChannel(root string) (*channel, error) {
	key, err := base64.StdEncoding.DecodeString(updateKey)
	if err != nil || len(key) != ed25519.PublicKeySize {
		return nil, errors.New("invalid update public key")
	}
	n, err := strconv.ParseInt(initialSequence, 10, 64)
	if err != nil || n < 1 {
		return nil, errors.New("invalid launcher release sequence")
	}
	dir := fmt.Sprintf("updates-%s-%.8x", platform, sha256.Sum256(key))
	return &channel{root, filepath.Join(root, dir), source[:strings.LastIndex(source, "/")+1],
		key, release{platform, n, digest}}, nil
}

func (c *channel) verify(data []byte) (release, error) {
	var envelope struct{ Payload, Signature []byte }
	var r release
	if len(data) > maxManifest || json.Unmarshal(data, &envelope) != nil ||
		!ed25519.Verify(c.key, envelope.Payload, envelope.Signature) {
		return r, errors.New("invalid OptoMech update signature")
	}
	if json.Unmarshal(envelope.Payload, &r) != nil || r.Platform != platform || r.Sequence < 1 {
		return r, errors.New("incompatible release metadata")
	}
	if h, err := hex.DecodeString(r.Digest); err != nil || len(h) != sha256.Size || strings.ToLower(r.Digest) != r.Digest {
		return r, errors.New("invalid update digest")
	}
	return r, nil
}

func (c *channel) path(r release) string {
	return filepath.Join(c.dir, strconv.FormatInt(r.Sequence, 10)+".json")
}

// A separate signed record per completed installation avoids racing a mutable
// "current" pointer if two workspaces finish downloads in a different order.
func (c *channel) cached() []release {
	result := []release{c.initial}
	entries, _ := os.ReadDir(c.dir)
	for _, entry := range entries {
		if !strings.HasSuffix(entry.Name(), ".json") {
			continue
		}
		path := filepath.Join(c.dir, entry.Name())
		data, err := os.ReadFile(path)
		if err != nil {
			continue
		}
		if r, err := c.verify(data); err == nil && r.Sequence > c.initial.Sequence && path == c.path(r) &&
			installed(filepath.Join(c.root, r.Digest)) {
			result = append(result, r)
		}
	}
	sort.Slice(result, func(i, j int) bool { return result[i].Sequence > result[j].Sequence })
	return result
}

func (c *channel) check(ctx context.Context, current release) error {
	req, err := http.NewRequestWithContext(ctx, "GET", c.base+"update-"+platform+".json", nil)
	if err != nil {
		return err
	}
	req.Header.Set("Cache-Control", "no-cache")
	client := http.Client{Timeout: 10 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return fmt.Errorf("update check: %s", resp.Status)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxManifest+1))
	if err != nil {
		return err
	}
	next, err := c.verify(data)
	if err != nil {
		return err
	}
	if next.Sequence <= current.Sequence || next.Sequence <= c.cached()[0].Sequence {
		return nil
	}
	// Only the digest comes from the feed. Never execute a URL or command from it.
	if _, err = install(ctx, c.root, c.base+"runtime-"+next.Digest+".bin", next.Digest, nil); err != nil {
		return err
	}
	if err = os.MkdirAll(c.dir, 0700); err != nil {
		return err
	}
	f, err := os.CreateTemp(c.dir, "pending-")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	_, err = f.Write(data)
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	return os.Rename(f.Name(), c.path(next))
}

func (c *channel) watch(ctx context.Context, current release, notice string) {
	for {
		err := c.check(ctx, current)
		if ctx.Err() != nil {
			return
		}
		if latest := c.cached()[0]; latest.Sequence > current.Sequence && latest.Digest != current.Digest {
			if notice != "" {
				os.WriteFile(notice, []byte("ready"), 0600)
			}
			return
		}
		delay := 6 * time.Hour
		if err != nil {
			fmt.Fprintln(os.Stderr, "OptoMech update deferred:", err)
			delay = 15 * time.Minute
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(delay):
		}
	}
}
