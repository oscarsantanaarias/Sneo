#pragma once
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <cstdint>
#include <chrono>
#include <filesystem>
#include <string>

// el contexto que no cabe en la vram ni en la ram: un archivo mapeado que se borra solo al cerrar el motor
// al abrirlo se reserva todo el espacio: si el disco no alcanza falla aqui y no a mitad de un chat
struct KvDisk {
    uint8_t* view = nullptr;
    uint64_t size = 0;
#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE map = nullptr;
#endif

    bool open(const std::string& folder, uint64_t bytes) {
        close();
        std::error_code error;
        std::filesystem::create_directories(folder, error);
        std::string stamp = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        size = bytes;
#ifdef _WIN32
        std::filesystem::path path = std::filesystem::path(folder) / ("context_" + std::to_string(GetCurrentProcessId()) + "_" + stamp + ".tmp");
        file = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if(file == INVALID_HANDLE_VALUE) return false;
        map = CreateFileMappingW(file, nullptr, PAGE_READWRITE, (DWORD)(bytes >> 32), (DWORD)bytes, nullptr);
        if(map) view = (uint8_t*)MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0, 0);
        if(!view) close();
#else
        std::string path = folder + "/context_" + std::to_string(getpid()) + "_" + stamp + ".tmp";
        int file = ::open(path.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
        if(file < 0) return false;
        unlink(path.c_str());
        if(posix_fallocate(file, 0, (off_t)bytes) == 0){
            void* at = mmap(nullptr, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_SHARED, file, 0);
            if(at != MAP_FAILED) view = (uint8_t*)at;
        }
        ::close(file);
        if(view) madvise(view, (size_t)bytes, MADV_RANDOM);
#endif
        return view != nullptr;
    }

    // en windows saca lo escrito de la memoria del proceso; linux ya baja solo las paginas de un archivo
    void settle(uint8_t* at, size_t bytes) {
#ifdef _WIN32
        VirtualUnlock(at, bytes);
#endif
    }

    void close() {
#ifdef _WIN32
        if(view) UnmapViewOfFile(view);
        if(map) CloseHandle(map);
        if(file != INVALID_HANDLE_VALUE) CloseHandle(file);
        map = nullptr;
        file = INVALID_HANDLE_VALUE;
#else
        if(view) munmap(view, (size_t)size);
#endif
        view = nullptr;
    }

    ~KvDisk() {
        close();
    }
};
