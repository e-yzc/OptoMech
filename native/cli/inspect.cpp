// Read-only loopback inspector. Edits live in the browser. The only input
// file is selected on the command line and no request can name a local file.
#ifdef _WIN32
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <shellapi.h>
#else
#include <sys/socket.h>
#include <netinet/in.h>
#include <unistd.h>
#include <spawn.h>
#include <poll.h>
#include <csignal>
extern char **environ;
#endif
#include "tracing/viewer_session.h"
#include "core/parallel.h"
#include <chrono>
#include <filesystem>
#include <charconv>
#include <cctype>
#include <fstream>
#include <iostream>
#include <random>

std::filesystem::path runtime_directory();
namespace optomech::inspect {
namespace {
using namespace std;
#ifdef _WIN32
using Handle=SOCKET;
constexpr auto invalid=INVALID_SOCKET;
struct Network {
    Network(){ WSADATA data; if (WSAStartup(MAKEWORD(2,2),&data)) throw runtime_error("Cannot start Winsock"); }
    ~Network(){ WSACleanup(); }
};
#else
using Handle=int;
constexpr auto invalid=-1;
struct Network {
    Network(){ signal(SIGPIPE,SIG_IGN); signal(SIGCHLD,SIG_IGN); }
};
#endif

struct Socket {
    Handle fd;
    explicit Socket(Handle s):fd(s) {}
    Socket(const Socket&)=delete;
    ~Socket(){
#ifdef _WIN32
        closesocket(fd);
#else
        close(fd);
#endif
    }
    void timeout() const {
#ifdef _WIN32
        DWORD t=3000;
#else
        timeval t{3,0};
#endif
        for (int option:{SO_RCVTIMEO,SO_SNDTIMEO})
            setsockopt(fd,SOL_SOCKET,option,reinterpret_cast<const char*>(&t),sizeof(t));
    }
    bool gone() const {
#ifdef _WIN32
        WSAPOLLFD event{fd,POLLRDNORM,0};
        if (WSAPoll(&event,1,0)<=0) return false;
#else
        pollfd event{fd,POLLIN,0};
        if (poll(&event,1,0)<=0) return false;
#endif
        char byte;
        return recv(fd,&byte,1,MSG_PEEK)<=0;
    }
    bool read(string& data) const {
        char chunk[8192];
        auto n=recv(fd,chunk,sizeof(chunk),0);
        if (n<=0) return false;
        data.append(chunk,size_t(n));
        return true;
    }
    void reply(string_view type,const string& body,bool ok=true) const {
        string head=ok ? "HTTP/1.1 200 OK\r\n" : "HTTP/1.1 400 Bad Request\r\n";
        head+="Cache-Control: no-store\r\nConnection: close\r\nReferrer-Policy: no-referrer\r\n"
              "X-Frame-Options: DENY\r\nX-Content-Type-Options: nosniff\r\nCross-Origin-Resource-Policy: same-origin\r\n"
              "Content-Type: "+string(type)+"\r\nContent-Length: "+to_string(body.size())+"\r\n\r\n";
        for (string_view left:{string_view(head),string_view(body)}) {
            while (!left.empty()) {
                auto n=send(fd,left.data(),int(min<size_t>(left.size(),65536)),0);
                if (n<=0) return;
                left.remove_prefix(size_t(n));
            }
        }
    }
};

string read_file(const filesystem::path& path) {
    ifstream in(path,ios::binary);
    if (!in) throw runtime_error("Cannot read "+path.u8string());
    return string(istreambuf_iterator<char>(in),{});
}

void open_page(string url) {
#ifdef _WIN32
    ShellExecuteA(nullptr,"open",url.c_str(),nullptr,nullptr,SW_SHOWNORMAL);
#else
#ifdef __APPLE__
    char command[]="/usr/bin/open";
#else
    char command[]="xdg-open";
#endif
    char *args[]={command,url.data(),nullptr};
    pid_t child;
    (void)posix_spawnp(&child,command,nullptr,nullptr,args,environ);
#endif
}

struct Inspector {
    Session session;
    const string yaml,host,base;
    const filesystem::path assets;
    void dispatch(const Socket& client) {
        string raw;
        size_t split;
        while ((split=raw.find("\r\n\r\n"))==string::npos) {
            if (raw.size()>16384 || !client.read(raw)) return;
        }
        istringstream lines(raw.substr(0,split));
        string method,path,version,line;
        if (!(lines>>method>>path>>version) || version!="HTTP/1.1" || path.compare(0,base.size(),base)) return;
        getline(lines,line);
        map<string,string> headers;
        while (getline(lines,line)) {
            if (!line.empty() && line.back()=='\r') line.pop_back();
            auto colon=line.find(':');
            if (colon==string::npos) return;
            string key=line.substr(0,colon);
            for (auto& c:key) c=char(tolower(static_cast<unsigned char>(c)));
            auto value=line.substr(colon+1);
            value.erase(0,value.find_first_not_of(" \t"));
            if (!headers.emplace(key,value).second) return;
        }
        if (headers["host"]!=host || headers.count("transfer-encoding")) return;
        path.erase(0,base.size());
        if (method=="GET") {
            if (path.empty()) client.reply("text/html; charset=utf-8",read_file(assets/"inspect.html"));
            else if (path=="source") client.reply("text/plain; charset=utf-8",yaml);
            else if (path=="studio.css") client.reply("text/css; charset=utf-8",read_file(assets/path));
            else if (path=="inspect.js" || path=="lighting.js" || path=="studio.js" ||
                     path=="three.module.min.js" || path=="OrbitControls.js")
                client.reply("text/javascript; charset=utf-8",read_file(assets/path));
            return;
        }
        if (method!="POST" || headers["origin"]!="http://"+host || headers["x-optomech"]!="inspect" ||
            (path!="preview" && path!="evaluate")) return;
        const string& size=headers["content-length"];
        size_t n=0;
        auto end=size.data()+size.size();
        auto parsed=from_chars(size.data(),end,n);
        if (parsed.ec!=errc{} || parsed.ptr!=end || n>4194304) throw invalid_argument("Expected at most 4 MiB of YAML");
        raw.erase(0,split+4);
        while (raw.size()<n) if (!client.read(raw)) return;
        raw.resize(n);
        auto last=chrono::steady_clock::now();
        const function<bool()> cancelled=[&] {
            auto now=chrono::steady_clock::now();
            if (now-last<chrono::milliseconds(10)) return false;
            last=now;
            return client.gone();
        };
        om::ScopedProbe probe(&cancelled);
        client.reply("application/octet-stream",session.evaluate(raw,path=="preview"));
    }
};
}

int serve(const std::filesystem::path& path,Records& records,std::size_t workers,bool open) {
    auto dir=std::filesystem::canonical(runtime_directory().parent_path())/"share/optomech/inspect";
    auto yaml=read_file(path);
    if (!std::filesystem::is_regular_file(dir/"inspect.html")) throw runtime_error("Viewer files are missing");
    Network network;
    Socket listener(socket(AF_INET,SOCK_STREAM,0));
    sockaddr_in addr{};
    addr.sin_family=AF_INET;
    addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
#ifdef _WIN32
    int len=sizeof(addr);
#else
    socklen_t len=sizeof(addr);
#endif
    auto* address=reinterpret_cast<sockaddr*>(&addr);
    if (listener.fd==invalid || ::bind(listener.fd,address,len) || listen(listener.fd,8) ||
        getsockname(listener.fd,address,&len)) throw runtime_error("Cannot start local viewer");
    string host="127.0.0.1:"+to_string(ntohs(addr.sin_port));
    random_device random;
    string base="/";
    for (int i=0;i<6;++i) base+=to_string(random())+"-";
    base.back()='/';
    Inspector app{{records,workers},std::move(yaml),host,base,dir};
    auto url="http://"+host+base;
    cout<<url<<endl;
    if (open) open_page(url);
    for (;;) {
        Socket client(accept(listener.fd,nullptr,nullptr));
        if (client.fd==invalid) throw runtime_error("Cannot accept local connection");
        client.timeout();
        try { app.dispatch(client); }
        catch (const exception& e) { client.reply("text/plain; charset=utf-8",e.what(),false); }
    }
}
}
