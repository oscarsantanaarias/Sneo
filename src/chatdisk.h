#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <new>
#include <string>
#include <vector>

// los chats leidos se guardan en el disco al cerrar o descargar el modelo y al volver siguen sin leerse otra vez
// un archivo por chat: marca, clave (modelo y ajustes con que se leyo), palabras y al final la memoria tal cual
struct ChatDisk {
    static constexpr uint64_t MARK = 0x3154414843454E53ULL;
    static constexpr uint64_t MOST = 20ULL << 30;    // entre todos los chats, se borran los mas viejos
    static constexpr uint64_t SPARE = 10ULL << 30;   // lo que siempre queda libre en el disco

    struct File {
        FILE* at = nullptr;
        bool ok = false;
        File(const std::string& path, bool write) {
#ifdef _WIN32
            at = _wfopen(std::filesystem::path(path).c_str(), write ? L"wb" : L"rb");
#else
            at = fopen(path.c_str(), write ? "wb" : "rb");
#endif
            ok = at != nullptr;
        }
        ~File() { if(at) fclose(at); }
        void put(const void* from, uint64_t bytes) {
            if(ok && bytes) ok = fwrite(from, 1, (size_t)bytes, at) == bytes;
        }
        void get(void* to, uint64_t bytes) {
            if(ok && bytes) ok = fread(to, 1, (size_t)bytes, at) == bytes;
        }
        template<class T> void put(const T& value) { put(&value, sizeof(T)); }
        template<class T> void get(T& value) { get(&value, sizeof(T)); }
        void put(const std::vector<int>& list) {
            put((uint64_t)list.size());
            put(list.data(), list.size() * 4);
        }
        void get(std::vector<int>& list) {
            uint64_t count = 0;
            get(count);
            if(count > (1ULL << 24)) ok = false;
            if(!ok) return;
            list.resize((size_t)count);
            get(list.data(), count * 4);
        }
        bool close() {
            if(at && fclose(at) != 0) ok = false;
            at = nullptr;
            return ok;
        }
    };

    static uint64_t mix(uint64_t sum, uint64_t value) {
        return (sum ^ value) * 0x100000001B3ULL;
    }

    static uint64_t sumOf(const std::string& text) {
        uint64_t sum = 0xCBF29CE484222325ULL;
        for(unsigned char c : text) sum = mix(sum, c);
        return sum;
    }

    static std::vector<std::filesystem::path> list(const std::string& folder) {
        std::vector<std::pair<std::filesystem::file_time_type, std::filesystem::path>> found;
        std::error_code e;
        for(auto& entry : std::filesystem::directory_iterator(folder, e)){
            if(entry.path().extension() == ".chat") found.push_back({entry.last_write_time(e), entry.path()});
        }
        std::sort(found.begin(), found.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
        std::vector<std::filesystem::path> paths;
        for(auto& item : found) paths.push_back(item.second);
        return paths;
    }

    static void clear(const std::string& folder) {
        std::error_code e;
        for(auto& path : list(folder)) std::filesystem::remove(path, e);
    }

    // deja sitio para uno nuevo borrando los mas viejos
    static bool makeRoom(const std::string& folder, uint64_t bytes) {
        std::error_code e;
        std::filesystem::create_directories(folder, e);
        std::vector<std::filesystem::path> kept = list(folder);
        uint64_t held = 0;
        for(auto& path : kept) held += std::filesystem::file_size(path, e);
        while(!kept.empty() && (held + bytes > MOST || std::filesystem::space(folder, e).available < bytes + SPARE)){
            held -= std::min<uint64_t>(held, std::filesystem::file_size(kept.back(), e));
            std::filesystem::remove(kept.back(), e);
            kept.pop_back();
        }
        return held + bytes <= MOST && std::filesystem::space(folder, e).available >= bytes + SPARE;
    }

    template<class Chat> static bool write(const std::string& folder, const std::string& key, Chat& chat) {
        if(!chat.room || !makeRoom(folder, chat.size)) return false;
        uint64_t name = sumOf(key);
        for(int id : chat.tokens) name = mix(name, (uint32_t)id);
        char text[24];
        snprintf(text, sizeof(text), "%016llx", (unsigned long long)name);
        std::filesystem::path path = std::filesystem::path(folder) / (std::string(text) + ".chat"), half = path;
        half += ".tmp";
        std::error_code e;
        {
            File out(half.string(), true);
            out.put(MARK);
            out.put((uint64_t)key.size());
            out.put(key.data(), key.size());
            for(const std::vector<int>* part : {&chat.tokens, &chat.first, &chat.turn, &chat.cell, &chat.token, &chat.place}) out.put(*part);
            for(size_t mark : chat.marks) out.put((uint64_t)mark);
            for(uint64_t bytes : chat.markBytes) out.put(bytes);
            out.put((uint64_t)chat.top);
            out.put(chat.shape);
            out.put(chat.size);
            out.put(chat.room.get(), chat.size);
            if(!out.close()){
                std::filesystem::remove(half, e);
                return false;
            }
        }
        std::filesystem::rename(half, path, e);
        if(e) std::filesystem::remove(half, e);
        else chat.file = path.string();
        return !chat.file.empty();
    }

    // sin all solo lee las palabras, la memoria se trae cuando ese chat vuelve
    template<class Chat> static bool read(const std::string& path, const std::string& key, Chat& chat, bool all) {
        File in(path, false);
        uint64_t mark = 0, size = 0;
        in.get(mark);
        in.get(size);
        if(!in.ok || mark != MARK || size != key.size()) return false;
        std::string held((size_t)size, 0);
        in.get(&held[0], size);
        if(!in.ok || held != key) return false;
        for(std::vector<int>* part : {&chat.tokens, &chat.first, &chat.turn, &chat.cell, &chat.token, &chat.place}) in.get(*part);
        for(size_t& place : chat.marks){
            uint64_t value = 0;
            in.get(value);
            place = (size_t)value;
        }
        for(uint64_t& bytes : chat.markBytes) in.get(bytes);
        uint64_t top = 0;
        in.get(top);
        chat.top = (size_t)top;
        in.get(chat.shape);
        in.get(chat.size);
        if(!in.ok) return false;
#ifdef _WIN32
        uint64_t here = (uint64_t)_ftelli64(in.at);
#else
        uint64_t here = (uint64_t)ftello(in.at);
#endif
        std::error_code e;
        if(std::filesystem::file_size(path, e) != here + chat.size) return false;
        chat.file = path;
        if(!all) return true;
        chat.room.reset(new(std::nothrow) uint8_t[(size_t)chat.size]);
        if(!chat.room) return false;
        in.get(chat.room.get(), chat.size);
        if(!in.ok) chat.room.reset();
        return in.ok;
    }
};
