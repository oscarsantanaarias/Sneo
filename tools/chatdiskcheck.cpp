// comprueba que un chat guardado en el disco vuelve igual y que uno roto o de otro modelo no entra
#include "../src/chatdisk.h"
#include <fstream>
#include <iostream>
struct Chat {
    std::vector<int> tokens, first, turn;
    size_t marks[4] = {};
    uint64_t markBytes[4] = {}, shape = 0, size = 0;
    size_t top = 0;
    std::unique_ptr<uint8_t[]> room;
    std::vector<int> cell, token, place;
    std::string file;
};
#define CHECK(x) if(!(x)){ std::cout << "failed: " #x << std::endl; return 1; }
int main() {
    std::string folder = (std::filesystem::temp_directory_path() / "sneo_chatdisk").string();
    std::filesystem::remove_all(folder);
    Chat a;
    for(int i = 0; i < 5000; i++) a.tokens.push_back(i * 7);
    a.first = {0, 7}; a.turn = {0, 7, 14}; a.cell = {3};
    a.marks[0] = 2; a.marks[2] = 3; a.markBytes[2] = 9; a.top = 40; a.shape = 77; a.size = 3000001;
    CHECK(!ChatDisk::write(folder, "k", a));
    a.room.reset(new uint8_t[a.size]);
    for(uint64_t i = 0; i < a.size; i++) a.room[i] = (uint8_t)(i * 31 + (i >> 9));
    CHECK(ChatDisk::write(folder, "k", a));
    CHECK(ChatDisk::list(folder).size() == 1);
    Chat b;
    CHECK(ChatDisk::read(a.file, "k", b, false) && !b.room && b.tokens == a.tokens);
    CHECK(ChatDisk::read(a.file, "k", b, true));
    CHECK(b.first == a.first && b.turn == a.turn && b.cell == a.cell && b.token.empty() && b.marks[2] == 3 && b.markBytes[2] == 9 && b.top == 40 && b.shape == 77);
    CHECK(b.size == a.size && !memcmp(b.room.get(), a.room.get(), a.size));
    Chat c;
    CHECK(!ChatDisk::read(a.file, "x", c, false) && !ChatDisk::read(a.file, "otro", c, false) && !ChatDisk::read(folder + "/no.chat", "k", c, false));
    std::filesystem::resize_file(a.file, a.size);
    CHECK(!ChatDisk::read(a.file, "k", c, false));
    std::filesystem::resize_file(a.file, 20);
    CHECK(!ChatDisk::read(a.file, "k", c, false));
    ChatDisk::clear(folder);
    CHECK(ChatDisk::list(folder).empty());
    std::filesystem::remove_all(folder);
    std::cout << "chatdisk ok" << std::endl;
}
