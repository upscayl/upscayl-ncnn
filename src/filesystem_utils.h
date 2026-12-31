#ifndef FILESYSTEM_UTILS_H
#define FILESYSTEM_UTILS_H

#include <stdio.h>
#include <vector>
#include <string>
#include <algorithm>
#include <cstring>
#include <cwctype>
#include <unordered_set>

#if _WIN32
#include <windows.h>
#include "win32dirent.h"
#else // _WIN32
#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>
#include <dirent.h>
#endif // _WIN32

#if __APPLE__
#include <mach-o/dyld.h>
#endif

#if _WIN32
typedef std::wstring path_t;
#define PATHSTR(X) L##X
#else
typedef std::string path_t;
#define PATHSTR(X) X
#endif

bool is_image_file(const std::string &filename)
{
    const std::vector<std::string> extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"};

    // Check if the filename contains a dot
    size_t last_dot = filename.find_last_of(".");
    if (last_dot == std::string::npos)
        return false; // No extension

    // Check if it's a hidden file without an extension
    if (filename[0] == '.' && last_dot == 0)
        return false; // No extension

    // Extract the extension and check if it's an image file extension
    std::string extension = filename.substr(last_dot);
    std::transform(extension.begin(), extension.end(), extension.begin(), ::tolower);
    return std::find(extensions.begin(), extensions.end(), extension) != extensions.end();
}

#if _WIN32
static bool path_is_directory(const path_t &path)
{
    DWORD attr = GetFileAttributesW(path.c_str());
    return (attr != INVALID_FILE_ATTRIBUTES) && (attr & FILE_ATTRIBUTE_DIRECTORY);
}

static int list_directory(const path_t &dirpath, std::vector<path_t> &imagepaths)
{
    imagepaths.clear();

    _WDIR *dir = _wopendir(dirpath.c_str());
    if (!dir)
    {
        fwprintf(stderr, L"🚨 Error: Failed to open directory - %ls\n", dirpath.c_str());
        return -1;
    }

    struct _wdirent *ent = 0;
    while ((ent = _wreaddir(dir)))
    {
        if (ent->d_type != DT_REG)
            continue;

        // Convert wide string to regular string
        std::wstring wfilename(ent->d_name);
        std::string filename(wfilename.begin(), wfilename.end());

        // fprintf(stderr, "filename: %s\n", filename.c_str());

        // Check if the file is an image
        if (is_image_file(filename))
        {
            // fprintf(stderr, "good filename: %s\n", filename.c_str());
            imagepaths.push_back(path_t(wfilename));
        }
    }

    _wclosedir(dir);
    std::sort(imagepaths.begin(), imagepaths.end());

    return 0;
}
#else  // _WIN32
static bool path_is_directory(const path_t &path)
{
    struct stat s;
    if (stat(path.c_str(), &s) != 0)
        return false;
    return S_ISDIR(s.st_mode);
}

static int list_directory(const path_t &dirpath, std::vector<path_t> &imagepaths)
{
    imagepaths.clear();

    DIR *dir = opendir(dirpath.c_str());
    if (!dir)
    {
        fprintf(stderr, "🚨 Error: Failed to open directory - %s\n", dirpath.c_str());
        return -1;
    }

    struct dirent *ent = 0;
    while ((ent = readdir(dir)))
    {
        if (ent->d_type != DT_REG)
            continue;

        std::string filename(ent->d_name);

        if (is_image_file(filename))
        {
            imagepaths.push_back(path_t(filename));
        }
    }

    closedir(dir);
    std::sort(imagepaths.begin(), imagepaths.end());

    return 0;
}
#endif // _WIN32

static path_t get_file_name_without_extension(const path_t &path)
{
    size_t dot = path.rfind(PATHSTR('.'));
    if (dot == path_t::npos)
        return path;

    return path.substr(0, dot);
}

static path_t get_file_extension(const path_t &path)
{
    size_t dot = path.rfind(PATHSTR('.'));
    if (dot == path_t::npos)
        return path_t();

    return path.substr(dot + 1);
}

// Key used to tell whether two batch output names would be the same file.
// On case-insensitive filesystems (Windows, macOS) names that differ only
// in case collide, so the key is case-folded there.
static path_t batch_output_name_key(const path_t &name, bool case_insensitive)
{
    if (!case_insensitive)
        return name;

#if _WIN32
    path_t key = name;
    for (size_t i = 0; i < key.size(); i++)
        key[i] = (wchar_t)std::towlower(key[i]);
    return key;
#else
    // path_t is UTF-8 here: fold code point by code point so non-ASCII
    // names (e.g. \u00c9 vs \u00e9 on APFS) collide as they would on disk.
    path_t key;
    for (size_t i = 0; i < name.size();)
    {
        unsigned char lead = (unsigned char)name[i];
        size_t length = 1;
        wchar_t codepoint = lead;
        if ((lead & 0xE0) == 0xC0 && i + 1 < name.size())
        {
            length = 2;
            codepoint = ((lead & 0x1F) << 6) | ((unsigned char)name[i + 1] & 0x3F);
        }
        else if ((lead & 0xF0) == 0xE0 && i + 2 < name.size())
        {
            length = 3;
            codepoint = ((lead & 0x0F) << 12) | (((unsigned char)name[i + 1] & 0x3F) << 6) | ((unsigned char)name[i + 2] & 0x3F);
        }
        else if ((lead & 0xF8) == 0xF0 && i + 3 < name.size())
        {
            length = 4;
            codepoint = ((lead & 0x07) << 18) | (((unsigned char)name[i + 1] & 0x3F) << 12) | (((unsigned char)name[i + 2] & 0x3F) << 6) | ((unsigned char)name[i + 3] & 0x3F);
        }

        if (length == 1)
        {
            key.push_back((char)std::towlower(codepoint));
            i += 1;
            continue;
        }

        wchar_t folded = (wchar_t)std::towlower(codepoint);
        if (folded < 0x80)
        {
            key.push_back((char)folded);
        }
        else if (folded < 0x800)
        {
            key.push_back((char)(0xC0 | (folded >> 6)));
            key.push_back((char)(0x80 | (folded & 0x3F)));
        }
        else if (folded < 0x10000)
        {
            key.push_back((char)(0xE0 | (folded >> 12)));
            key.push_back((char)(0x80 | ((folded >> 6) & 0x3F)));
            key.push_back((char)(0x80 | (folded & 0x3F)));
        }
        else
        {
            key.push_back((char)(0xF0 | (folded >> 18)));
            key.push_back((char)(0x80 | ((folded >> 12) & 0x3F)));
            key.push_back((char)(0x80 | ((folded >> 6) & 0x3F)));
            key.push_back((char)(0x80 | (folded & 0x3F)));
        }
        i += length;
    }
    return key;
#endif
}

// Pick the output filename for one input in a batch, and record it in
// assigned_keys so no later input in the same batch reuses it. The usual
// name is "<name without extension>.<format>"; if that is taken, fall back
// to "<full name>.<format>", then to "<full name>-2.<format>", "-3", ...
// Checking every candidate (not just the previous file in sorted order)
// is what stops e.g. photo.jpg / photo.mask.png / photo.png from writing
// two results to photo.png and silently losing one of them.
static path_t assign_batch_output_filename(const path_t &filename, const path_t &format, bool case_insensitive, std::unordered_set<path_t> &assigned_keys)
{
    path_t candidates[2] = {
        get_file_name_without_extension(filename) + PATHSTR('.') + format,
        filename + PATHSTR('.') + format,
    };

    for (int i = 0; i < 2; i++)
    {
        path_t key = batch_output_name_key(candidates[i], case_insensitive);
        if (assigned_keys.insert(key).second)
            return candidates[i];
    }

    for (int suffix = 2;; suffix++)
    {
#if _WIN32
        path_t candidate = filename + PATHSTR('-') + std::to_wstring(suffix) + PATHSTR('.') + format;
#else
        path_t candidate = filename + PATHSTR('-') + std::to_string(suffix) + PATHSTR('.') + format;
#endif
        path_t key = batch_output_name_key(candidate, case_insensitive);
        if (assigned_keys.insert(key).second)
            return candidate;
    }
}

#if _WIN32
static path_t get_executable_directory()
{
    wchar_t filepath[256];
    GetModuleFileNameW(NULL, filepath, 256);

    wchar_t *backslash = wcsrchr(filepath, L'\\');
    backslash[1] = L'\0';

    return path_t(filepath);
}
#elif __APPLE__
static path_t get_executable_directory()
{
    char filepath[256];
    uint32_t size = sizeof(filepath);
    _NSGetExecutablePath(filepath, &size);

    char *slash = strrchr(filepath, '/');
    slash[1] = '\0';

    return path_t(filepath);
}
#else
static path_t get_executable_directory()
{
    char filepath[256];
    readlink("/proc/self/exe", filepath, 256);

    char *slash = strrchr(filepath, '/');
    slash[1] = '\0';

    return path_t(filepath);
}
#endif

static bool filepath_is_readable(const path_t &path)
{
#if _WIN32
    FILE *fp = _wfopen(path.c_str(), L"rb");
#else  // _WIN32
    FILE *fp = fopen(path.c_str(), "rb");
#endif // _WIN32
    if (!fp)
        return false;

    fclose(fp);
    return true;
}

static path_t sanitize_filepath(const path_t &path)
{
    if (filepath_is_readable(path))
        return path;

    return get_executable_directory() + path;
}

#endif // FILESYSTEM_UTILS_H
