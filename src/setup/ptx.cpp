// Copyright (C) 2026 Q2RTX contributors
// SPDX-License-Identifier: MIT
//
// Registers hold raw bits (uint, uint64_t, bool) and are reinterpreted where they are used, as PTX does. Pointers are
// buffer device addresses; the arguments are a buffer too, and its address is the only push constant. An instruction or
// modifier that is not known stops the conversion.
#include "ptx.hpp"

#include <algorithm>
#include <functional>
#include <iterator>
#include <optional>
#include <set>

namespace usvk::setup::ptx {
namespace {

using std::string;
using std::string_view;
using std::to_string;

[[noreturn]] void unknown(const Instruction &x)
{
    string text = x.op;
    for (const string &arg : x.args)
        text += " " + arg;
    throw Error("unknown PTX: " + text);
}

bool isWord(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; }
bool isDigit(char c) { return c >= '0' && c <= '9'; }
bool isSpace(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
bool startsWith(string_view text, string_view start) { return text.substr(0, start.size()) == start; }
bool endsWith(string_view text, string_view end) { return text.size() >= end.size() && text.substr(text.size() - end.size()) == end; }

string_view strip(string_view text)
{
    while (!text.empty() && isSpace(text.front()))
        text.remove_prefix(1);
    while (!text.empty() && isSpace(text.back()))
        text.remove_suffix(1);
    return text;
}

// Reads a text from left to right; each step fails or moves on.
struct Scan {
    string_view text;
    size_t at = 0;

    bool done() const { return at >= text.size(); }
    bool is(string_view what)
    {
        if (text.substr(at, what.size()) != what)
            return false;
        at += what.size();
        return true;
    }
    bool space()
    {
        const size_t start = at;
        while (!done() && isSpace(text[at]))
            ++at;
        return at > start;
    }
    template <typename Test> string_view while_(Test test)
    {
        const size_t start = at;
        while (!done() && test(text[at]))
            ++at;
        return text.substr(start, at - start);
    }
    string_view word() { return while_(isWord); }
    string_view digits() { return while_(isDigit); }
};

// ---- Reading ----

string unpackLz4(const uint8_t *data, size_t size, size_t full)
{
    string out;
    out.reserve(full);
    size_t i = 0;
    const auto byte = [&]() -> size_t {
        if (i >= size)
            throw Error("damaged PTX in the DLL");
        return data[i++];
    };
    const auto length = [&](size_t n) {
        if (n == 15)
            for (size_t more = 255; more == 255; n += more)
                more = byte();
        return n;
    };
    while (i < size) {
        const size_t token = byte(), literal = length(token >> 4);
        if (literal > size - i)
            throw Error("damaged PTX in the DLL");
        out.append(reinterpret_cast<const char *>(data + i), literal);
        i += literal;
        if (i >= size || out.size() >= full)
            break;
        const size_t low = byte(), back = low | byte() << 8, n = length(token & 15) + 4;
        if (!back || back > out.size())
            throw Error("damaged PTX in the DLL");
        for (size_t k = 0; k < n; ++k)
            out += out[out.size() - back];
    }
    out.resize(std::min(out.size(), full));
    return out;
}

string withoutComments(const string &text)
{
    string lines, out;
    for (size_t i = 0; i < text.size();) {
        if (text.compare(i, 2, "//") == 0) {
            i = std::min(text.find('\n', i), text.size());
            continue;
        }
        lines += text[i++];
    }
    for (size_t i = 0; i < lines.size();) {
        if (lines.compare(i, 2, "/*") == 0) {
            const size_t end = lines.find("*/", i + 2);
            if (end != string::npos) {
                i = end + 2;
                continue;
            }
        }
        out += lines[i++];
    }
    return out;
}

// ".shared .align N .KIND NAME[SIZE]"
bool sharedArray(string_view line, string &name, uint32_t &size)
{
    Scan s{line};
    if (!s.is(".shared .align ") || s.digits().empty() || !s.is(" .") || s.word().empty() || !s.is(" "))
        return false;
    name = s.word();
    if (name.empty() || !s.is("["))
        return false;
    const string_view count = s.digits();
    if (count.empty() || !s.is("]"))
        return false;
    size = uint32_t(std::stoul(string(count)));
    return true;
}

// Several plain parameters become one block with offsets.
string joinParameters(const string &text)
{
    string out;
    for (size_t i = 0; i < text.size();) {
        const size_t next = std::min(text.find(".entry", i + 1), text.size());
        const string_view part = string_view(text).substr(i, next - i);
        i = next;
        Scan s{part};
        string name;
        std::map<string, uint32_t, std::less<>> places;
        uint32_t end = 0;
        const bool plain = [&] {
            if (!s.is(".entry") || !s.space())
                return false;
            name = s.word();
            s.space();
            if (name.empty() || !s.is("("))
                return false;
            for (;;) {
                s.space();
                if (s.is(")"))
                    return !places.empty();
                if (!s.is(".param") || !s.space() || !s.is("."))
                    return false;
                const string_view kind = s.word();
                if (!s.space())
                    return false;
                const string_view parameter = s.word();
                const size_t digit = kind.find_first_of("0123456789");
                if (parameter.empty() || digit == string_view::npos)
                    return false;
                const uint32_t size = uint32_t(std::stoul(string(kind.substr(digit)))) / 8;
                if (!size)
                    return false;
                const uint32_t place = (end + size - 1) / size * size;
                places.emplace(parameter, place);
                end = place + size;
                s.space();
                s.is(",");
            }
        }();
        if (!plain) {
            out += part;
            continue;
        }
        out += cat({".entry ", name, "(.param .align 8 .b8 ", name, "_block[", to_string(end), "])"});
        for (string_view body = part.substr(s.at); !body.empty();) {
            Scan b{body};
            if (b.is("[")) {
                b.space();
                const auto place = places.find(b.word());
                b.space();
                if (place != places.end() && b.is("]")) {
                    out += cat({"[", name, "_block+", to_string(place->second), "]"});
                    body.remove_prefix(b.at);
                    continue;
                }
            }
            out += body.front();
            body.remove_prefix(1);
        }
    }
    return out;
}

std::vector<string> splitArguments(const string &text)
{
    std::vector<string> out;
    int depth = 0;
    size_t start = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        depth += (text[i] == '{' || text[i] == '[') - (text[i] == '}' || text[i] == ']');
        if (text[i] == ',' && !depth) {
            out.emplace_back(strip(string_view(text).substr(start, i - start)));
            start = i + 1;
        }
    }
    if (!strip(string_view(text).substr(start)).empty())
        out.emplace_back(strip(string_view(text).substr(start)));
    return out;
}

} // namespace

std::vector<string> modules(const Bytes &dll)
{
    std::vector<string> texts;
    static const uint8_t magic[] = {0x50, 0xED, 0x55, 0xBA};
    for (size_t at = 0;;) {
        at = size_t(std::search(dll.begin() + ptrdiff_t(at), dll.end(), magic, magic + 4) - dll.begin());
        if (at + 16 > dll.size())
            return texts;
        const uint64_t size = read<uint64_t>(dll, at + 8);
        if (read<uint16_t>(dll, at + 4) != 1 || read<uint16_t>(dll, at + 6) != 16 || !size || size > dll.size() - at - 16) {
            at += 4;
            continue;
        }
        const size_t end = at + 16 + size_t(size);
        for (size_t part = at + 16; part + 24 < end;) {
            const uint32_t header = read<uint32_t>(dll, part + 4);
            const uint64_t length = read<uint64_t>(dll, part + 8);
            if (header < 32 || header > 4096 || length > end - part)
                break;
            if (read<uint16_t>(dll, part) == 1) {
                const uint32_t packed = read<uint32_t>(dll, part + 16);
                const uint64_t full = read<uint64_t>(dll, part + 56);
                const size_t held = packed ? packed : size_t(length);
                const uint8_t *body = setup::at(dll, part + header, held);
                if (packed && full > 1u << 28)
                    throw Error("damaged PTX in the DLL");
                string text = packed ? unpackLz4(body, held, size_t(full)) : string(reinterpret_cast<const char *>(body), held);
                while (!text.empty() && !text.back())
                    text.pop_back();
                texts.push_back(std::move(text));
            }
            part += header + size_t(length);
        }
        at = end;
    }
}

string firstEntry(const string &text)
{
    for (size_t i = 0; (i = text.find(".entry", i)) != string::npos; i += 6) {
        Scan s{text, i + 6};
        if (s.space()) {
            const string_view name = s.word();
            if (!name.empty())
                return string(name);
        }
    }
    return {};
}

bool hasTarget(const string &text, const string &target)
{
    for (size_t i = 0; (i = text.find(".target", i)) != string::npos; i += 7) {
        Scan s{text, i + 7};
        if (s.space() && s.word() == target)
            return true;
    }
    return false;
}

Entry parse(const string &original)
{
    string text = withoutComments(original);
    std::vector<std::pair<string, uint32_t>> moduleShared;
    for (size_t i = 0; i < text.size();) {
        const size_t end = std::min(text.find('\n', i), text.size());
        string name;
        uint32_t size;
        if (sharedArray(string_view(text).substr(i, end - i), name, size))
            moduleShared.emplace_back(name, size);
        i = end + 1;
    }
    text = joinParameters(text);

    Entry entry;
    Scan s{text};
    for (size_t i = 0;; i += 6) {
        i = text.find(".entry", i);
        if (i == string::npos)
            throw Error("PTX without an entry point");
        s.at = i + 6;
        if (!s.space())
            continue;
        entry.name = s.word();
        s.space();
        if (!s.is("("))
            continue;
        s.space();
        if (!s.is(".param .align ") || s.digits().empty() || !s.is(" .b8 "))
            continue;
        entry.param = s.word();
        if (!s.is("[") || s.digits().empty() || !s.is("]"))
            continue;
        s.space();
        if (s.is(")"))
            break;
    }
    size_t i = text.find('{', s.at);
    if (i == string::npos)
        throw Error("PTX without an entry point");
    ++i;

    std::vector<std::unordered_map<string, string>> scopes(1);
    int blocks = 0;
    string words;
    const auto renamed = [&](const string &token) -> const string & {
        for (auto scope = scopes.rbegin(); scope != scopes.rend(); ++scope) {
            const auto found = scope->find(token);
            if (found != scope->end())
                return found->second;
        }
        return token;
    };
    while (!scopes.empty()) {
        if (i >= text.size())
            throw Error("PTX ends too early");
        const char ch = text[i++];
        if ((ch == '{' || ch == '}') && strip(words).empty()) {
            if (ch == '{') {
                ++blocks;
                scopes.emplace_back();
            } else {
                scopes.pop_back();
            }
            words.clear();
            continue;
        }
        if (ch == ':') {
            Scan label{words};
            label.space();
            const size_t start = label.at;
            label.is("$");
            if (!label.word().empty() && label.done()) {
                Instruction x;
                x.op = "label";
                x.label = words.substr(start);
                entry.code.push_back(std::move(x));
                words.clear();
                continue;
            }
        }
        if (ch != ';') {
            words += ch;
            continue;
        }
        string line;
        for (Scan w{words}; w.space(), !w.done();) {
            if (!line.empty())
                line += ' ';
            line += w.while_([](char c) { return !isSpace(c); });
        }
        words.clear();
        Scan l{line};
        string name;
        uint32_t size;
        if (l.is(".reg")) {
            l.space();
            if (!l.is("."))
                throw Error("unknown PTX: " + line);
            const string kind(l.word());
            l.space();
            for (const string &item : splitArguments(line.substr(l.at))) {
                std::vector<string> names{item};
                const size_t open = item.find('<');
                if (open != string::npos) {
                    names.clear();
                    for (unsigned long k = 0, n = std::stoul(item.substr(open + 1)); k < n; ++k)
                        names.push_back(item.substr(0, open) + to_string(k));
                }
                for (const string &one : names) {
                    const string full = scopes.size() == 1 ? one : cat({one, "_s", to_string(blocks)});
                    scopes.back()[one] = full;
                    entry.regs[full] = kind;
                }
            }
        } else if (sharedArray(line, name, size)) {
            entry.shared.emplace_back(name, size);
        } else if (!line.empty() && line[0] != '.') {
            Instruction x;
            if (l.is("@")) {
                x.neg = l.is("!");
                x.pred = renamed(string(l.while_([](char c) { return !isSpace(c); })));
                l.space();
            }
            x.op = l.while_([](char c) { return isWord(c) || c == '.' || c == ':'; });
            if (x.op.empty() || x.op[0] < 'a' || x.op[0] > 'z')
                throw Error("unknown PTX: " + line);
            l.space();
            string args;
            while (!l.done()) {
                const size_t start = l.at;
                if (line[l.at] == '%' || line[l.at] == '$')
                    ++l.at;
                if (!l.done() && isWord(line[l.at]) && !isDigit(line[l.at])) {
                    l.while_([](char c) { return isWord(c) || c == '$'; });
                    args += renamed(line.substr(start, l.at - start));
                } else {
                    l.at = start + 1;
                    args += line[start];
                }
            }
            x.args = splitArguments(args);
            entry.code.push_back(std::move(x));
        }
    }
    string used;
    for (const Instruction &x : entry.code)
        for (const string &arg : x.args)
            used += arg + " ";
    for (const auto &item : moduleShared) {
        if (used.find(item.first) == string::npos)
            continue;
        const auto old = std::find_if(entry.shared.begin(), entry.shared.end(), [&](const auto &x) { return x.first == item.first; });
        if (old != entry.shared.end())
            old->second = item.second;
        else
            entry.shared.push_back(item);
    }
    return entry;
}

namespace {

// ---- Names, operands and arguments of one entry point ----

const char *const HEAD = R"(#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_KHR_memory_scope_semantics : require
)";
const char *const BUFFERS = R"(layout(buffer_reference,std430,buffer_reference_align=4) buffer G1{uint v;};
layout(buffer_reference,std430,buffer_reference_align=2) buffer G2{uint16_t v;};
layout(buffer_reference,std430,buffer_reference_align=16) readonly buffer G4{uvec4 v;};
layout(buffer_reference,std430,buffer_reference_align=8) readonly buffer G8{uvec2 v;};
)";
const char *const CASTS = R"(f16vec2 H(uint x){return unpackFloat2x16(x);}
uint U(f16vec2 x){return packFloat2x16(x);}
float16_t h(uint x){return unpackFloat2x16(x).x;}
uint u(float16_t x){return packFloat2x16(f16vec2(x,0.hf));}
float F(uint x){return uintBitsToFloat(x);}
uint I(float x){return floatBitsToUint(x);}
)";
const char *const IMAGE_HELPERS = R"(uint lane,tid;
uint L[16];
float clamp0(float x){return min(max(x,0.),1.);}
float16_t clamp0(float16_t x){return min(max(x,0.hf),1.hf);}
f16vec2 clamp0(f16vec2 x){return min(max(x,f16vec2(0.hf)),f16vec2(1.hf));}
uint f2u(float x){return x>0.?uint(min(x,4294967040.)):0u;}
float mulrm(float a,float b){precise float p=a*b;precise float e=fma(a,b,-p);if(!(e<0.)||isinf(p))return p;uint u=floatBitsToUint(p);return p==0.?-1.1754944e-38:uintBitsToFloat(p>0.?u-1u:u+1u);}
float mulrp(float a,float b){return -mulrm(-a,b);}
float addrz(float a,float b){precise float s=a+b;precise float t=s-a;precise float e=(a-(s-t))+(b-t);return s!=0.&&e!=0.&&(e<0.)==(s>0.)?uintBitsToFloat(floatBitsToUint(s)-1u):s;}
uint P1(uint64_t o){return G1(params+o).v;}
uint P2(uint64_t o){return bitfieldExtract(G1(params+(o&~3ul)).v,int(o&2ul)*8,16);}
uint P0(uint64_t o){return bitfieldExtract(G1(params+(o&~3ul)).v,int(o&3ul)*8,8);}
)";
// Lanes exchange values through shared memory, so any subgroup width works. The two halves take turns: one is written
// again only once everybody has read it.
const char *const SWAP_HELPER = R"(shared uint Y[2*gl_WorkGroupSize.x];
uint turn=0u;
uint swap(uint x,uint l){uint s=(turn++&1u)*gl_WorkGroupSize.x;Y[s+tid]=x;barrier();return Y[s+(tid&~31u)+(l&31u)];}
)";

const char *glslType(const string &type)
{
    if (type == "pred")
        return "bool";
    if (type == "b64" || type == "f64")
        return "uint64_t";
    if (type.size() == 3 && string("usbf").find(type[0]) != string::npos && (endsWith(type, "16") || endsWith(type, "32")))
        return "uint";
    throw Error("unknown PTX register type " + type);
}

int64_t integer(const string &text)
{
    size_t used = 0;
    int64_t value = 0;
    try {
        value = text.size() > 1 && text[0] != '-' ? int64_t(std::stoull(text, &used, 0)) : std::stoll(text, &used, 0);
    } catch (const std::exception &) {
        used = 0;
    }
    if (!used || used != text.size())
        throw Error("unknown PTX operand " + text);
    return value;
}

std::vector<string> items(string_view text)
{
    const auto edge = [](char c) { return c == '{' || c == '}' || c == ' '; };
    while (!text.empty() && edge(text.front()))
        text.remove_prefix(1);
    while (!text.empty() && edge(text.back()))
        text.remove_suffix(1);
    std::vector<string> out;
    for (size_t comma; (comma = text.find(',')) != string_view::npos; text.remove_prefix(comma + 1))
        out.emplace_back(strip(text.substr(0, comma)));
    out.emplace_back(strip(text));
    return out;
}

// "[base+offset]"
std::pair<string, string> addressParts(const string &text)
{
    Scan s{text};
    string base, offset;
    if (s.is("[")) {
        s.space();
        base = s.while_([](char c) { return !isSpace(c) && c != '+' && c != ']'; });
        s.space();
        if (s.is("+")) {
            s.space();
            const size_t start = s.at;
            s.is("-");
            s.digits();
            offset = text.substr(start, s.at - start);
            s.space();
        }
        if (!base.empty() && s.is("]") && s.done())
            return {base, offset};
    }
    throw Error("unknown PTX address " + text);
}

// "[handle, {x, y}]"
std::pair<string, std::vector<string>> place(const string &text)
{
    const size_t open = text.find('{'), close = text.rfind('}');
    if (text[0] != '[' || open == string::npos || close == string::npos)
        throw Error("unknown PTX place " + text);
    string_view reg = strip(string_view(text).substr(1, open - 1));
    if (reg.empty() || reg.back() != ',')
        throw Error("unknown PTX place " + text);
    reg.remove_suffix(1);
    return {string(strip(reg)), items(string_view(text).substr(open + 1, close - open - 1))};
}

std::vector<string> split(const string &text, char by)
{
    std::vector<string> out;
    size_t start = 0;
    for (size_t i; (i = text.find(by, start)) != string::npos; start = i + 1)
        out.push_back(text.substr(start, i - start));
    out.push_back(text.substr(start));
    return out;
}

string quoted(string_view pattern, const std::vector<string> &values) // "{0}+{1}"
{
    string out;
    for (size_t i = 0; i < pattern.size(); ++i)
        if (pattern[i] == '{' && i + 2 < pattern.size() && pattern[i + 2] == '}') {
            out += values.at(size_t(pattern[i + 1] - '0'));
            i += 2;
        } else {
            out += pattern[i];
        }
    return out;
}

// Vulkan formats that are read as unsigned integers.
bool isIntegerFormat(int format)
{
    static const std::set<int> formats = {13, 17, 20, 32, 41, 42, 74, 81, 98, 101, 107};
    return formats.count(format) != 0;
}

class ImageShader {
public:
    ImageShader(const Entry &entry, uint32_t width, uint32_t threads, const std::map<int, int> &formats)
        : entry_(entry), threads_(threads), formats_(formats)
    {
        const string w = to_string(width), h = to_string(threads / width);
        special_ = {{"%laneid", "lane"}, {"%tid.x", "(tid%" + w + "u)"}, {"%tid.y", "(tid/" + w + "u)"}, {"%tid.z", "(tid>>5)"},
                    {"%ntid.x", w + "u"}, {"%ntid.y", h + "u"}};
        for (const auto &item : entry.shared) {
            shared_[item.first] = sharedSize_;
            sharedSize_ += (item.second + 15) / 16 * 16;
        }
        for (const Instruction &x : entry.code) {
            if (x.args.empty() || startsWith(x.op, "st.") || startsWith(x.op, "sust") || startsWith(x.op, "bra"))
                continue;
            if (x.args[0][0] == '{') {
                for (const string &reg : items(x.args[0]))
                    sources_[reg].push_back(&x);
            } else {
                sources_[x.args[0]].push_back(&x);
            }
        }
    }

    string build();

private:
    const Entry &entry_;
    uint32_t threads_, sharedSize_ = 0;
    const std::map<int, int> &formats_;
    std::map<string, string> special_;
    std::map<string, uint32_t> shared_;
    std::unordered_map<string, size_t> numbers_;
    std::vector<string> order_;
    std::unordered_map<string, std::vector<const Instruction *>> sources_;
    std::set<int64_t> textures_, images_;
    bool swaps_ = false, atomics_ = false;

    using Parts = std::vector<string>;

    string name(const string &reg)
    {
        const auto [it, isNew] = numbers_.emplace(reg, order_.size());
        if (isNew)
            order_.push_back(reg);
        return "r" + to_string(it->second);
    }

    bool isRegister(const string &arg) const { return entry_.regs.count(arg) != 0; }

    string value(const string &arg, int bits = 32)
    {
        if (isRegister(arg))
            return name(arg);
        const auto special = special_.find(arg);
        if (special != special_.end())
            return special->second;
        if (arg.size() >= 8 && endsWith(string_view(arg).substr(0, arg.size() - 1), "ctaid.") && arg[0] == '%')
            return (arg[1] == 'n' ? "gl_NumWorkGroups." : "gl_WorkGroupID.") + arg.substr(arg.size() - 1);
        if (arg == "WARP_SZ")
            return bits == 64 ? "32ul" : "32u";
        const auto shared = shared_.find(arg);
        if (shared != shared_.end())
            return to_string(shared->second) + "u";
        if (arg == entry_.param || startsWith(arg, "__local_depot")) // the stack starts at 0
            return "0ul";
        if (startsWith(arg, "0f"))
            return "0x" + arg.substr(2) + "u";
        uint64_t number = uint64_t(integer(arg));
        if (bits < 64)
            number &= (uint64_t(1) << bits) - 1;
        string digits;
        do
            digits.insert(digits.begin(), "0123456789abcdef"[number & 15]);
        while (number >>= 4);
        return "0x" + digits + (bits == 64 ? "ul" : "u");
    }

    string signed_(const string &arg) { return "int(" + value(arg) + ")"; }
    string signed16(const string &arg) { return "(int(" + value(arg, 16) + "<<16)>>16)"; }
    string low16(const string &arg) { return "(" + value(arg, 16) + "&0xffffu)"; }

    string address(const string &text, int bits)
    {
        const auto [base, offset] = addressParts(text);
        string out = value(base, bits);
        if (!offset.empty())
            out += "+" + value(offset, bits);
        return out;
    }

    const Instruction &source(const string &reg) const
    {
        const auto found = sources_.find(reg);
        if (found == sources_.end() || found->second.size() != 1)
            throw Error("cannot follow PTX register " + reg);
        return *found->second[0];
    }

    int64_t offset(const string &reg) const
    {
        if (reg == entry_.param)
            return 0;
        const Instruction &x = source(reg);
        if (x.op == "mov.b64" || x.op == "mov.u64")
            return offset(x.args.at(1));
        if (x.op == "add.s64" || x.op == "add.u64")
            return offset(x.args.at(1)) + integer(x.args.at(2));
        unknown(x);
    }

    // The argument offset a texture or image came from.
    int64_t handle(const string &reg) const
    {
        const Instruction &x = source(reg);
        if (x.op == "mov.u64" || x.op == "mov.b64")
            return handle(x.args.at(1));
        if (x.op != "ld.param.u64" && x.op != "ld.param.v2.u64")
            unknown(x);
        const auto [base, more] = addressParts(x.args.at(1));
        int64_t at = offset(base) + (more.empty() ? 0 : integer(more));
        if (x.op == "ld.param.v2.u64") {
            const std::vector<string> group = items(x.args[0]);
            at += 8 * (std::find(group.begin(), group.end(), reg) - group.begin());
        }
        return at;
    }

    bool isInteger(int64_t at) const
    {
        const auto found = formats_.find(int(at));
        return found != formats_.end() && isIntegerFormat(found->second);
    }

    string swap(const string &x, const string &lane)
    {
        swaps_ = true;
        return cat({"swap(", x, ",", lane, ")"});
    }

    string texture(const Instruction &x, const Parts &p)
    {
        const auto [reg, at] = place(x.args.at(1));
        const int64_t from = handle(reg);
        const std::vector<string> targets = items(x.args[0]);
        textures_.insert(from);
        const string number = to_string(from);
        const auto spread = [&](const char *before, const char *after) {
            string out;
            for (size_t k = 0; k < targets.size(); ++k)
                out += cat({name(targets[k]), before, "t[", to_string(k), "]", after, ";"});
            return out + "}";
        };
        string read;
        if (p[0] == "tld4") {
            if (p.size() < 4 || p[1] != "r" || p[2] != "2d" || p[3] != "v4")
                unknown(x);
            read = cat({"textureGather(T", number, ",vec2(F(", value(at.at(0)), "),F(", value(at.at(1)), ")),0)"});
        } else if (endsWith(x.op, ".s32")) {
            read = cat({"texelFetch(T", number, ",ivec2(", signed_(at.at(0)), ",", signed_(at.at(1)), "),0)"});
            if (endsWith(x.op, ".u32.s32") || isInteger(from)) {
                if (!isInteger(from))
                    read = "floatBitsToUint(" + read + ")";
                return "{uvec4 t=" + read + ";" + spread("=", "");
            }
        } else {
            const string level = x.args.size() > 2 ? "F(" + value(x.args[2]) + ")" : "0.";
            read = cat({"textureLod(T", number, ",vec2(F(", value(at.at(0)), "),F(", value(at.at(1)), ")),", level, ")"});
        }
        if (x.op.find(".f16.") != string::npos)
            return "{f16vec4 t=f16vec4(" + read + ");" + spread("=u(", ")");
        return "{vec4 t=" + read + ";" + spread("=I(", ")");
    }

    string storeImage(const Instruction &x, const Parts &p)
    {
        const auto [reg, at] = place(x.args.at(0));
        const int64_t to = handle(reg);
        const string number = to_string(to);
        std::vector<string> values;
        for (const string &z : items(x.args.at(1)))
            values.push_back(value(z));
        images_.insert(to);
        const string start = "imageStore(O" + number + ",";
        if (x.op == "sust.b.2d.b32.zero") // x counts bytes: two pixels of one 16-bit float
            return cat({"{ivec2 c=ivec2(", signed_(at.at(0)), ">>1,", signed_(at.at(1)), ");vec2 t=vec2(H(", values[0], "));", start,
                        "c,vec4(t.x));", start, "c+ivec2(1,0),vec4(t.y));}"});
        const auto joined = [&](const char *cast) {
            string out;
            for (const string &z : values)
                out += cat({out.empty() ? "" : ",", cast, *cast ? "(" : "", z, *cast ? ")" : ""});
            return out;
        };
        if (x.op == "sust.b.2d.v4.b16.zero")
            return cat({start, "ivec2(", signed_(at.at(0)), ">>3,", signed_(at.at(1)), "),vec4(", joined("h"), "));"});
        if (x.op == "sust.b.2d.v2.b16.zero")
            return cat({start, "ivec2(", signed_(at.at(0)), ">>2,", signed_(at.at(1)), "),vec4(h(", values.at(0), "),h(", values.at(1), "),0.,0.));"});
        if (p.at(1) != "p")
            unknown(x);
        while (values.size() < 4)
            values.push_back("0u");
        const string texel = isInteger(to) ? "uvec4(" + joined("") + ")" : "vec4(" + joined("F") + ")";
        return cat({start, "ivec2(", signed_(at.at(0)), ",", signed_(at.at(1)), "),", texel, ");"});
    }

    string memory(const Instruction &x, const Parts &p)
    {
        const bool store = p[0] == "st";
        const string &space = p.at(p.at(1) == "weak" ? 2 : 1);
        const int size = int(integer(p.back().substr(1)));
        const std::vector<string> group = items(x.args.at(store ? 1 : 0));
        const string at = address(x.args.at(store ? 0 : 1), space == "shared" ? 32 : 64);
        if (space != "param" && space != "global" && space != "shared" && (space != "local" || size != 32))
            unknown(x);
        string out;
        if (space == "param") {
            for (size_t k = 0; k < group.size(); ++k) {
                if (size == 64)
                    out += cat({name(group[k]), "=packUint2x32(uvec2(P1(", at, "+", to_string(8 * k), "ul),P1(", at, "+", to_string(8 * k + 4), "ul)));"});
                else if (size == 8 || size == 16 || size == 32)
                    out += cat({name(group[k]), "=", size == 8 ? "P0" : size == 16 ? "P2" : "P1", "(", at, "+", to_string(k * size_t(size) / 8), "ul);"});
                else
                    unknown(x);
            }
            return out;
        }
        const auto word = [&](size_t k) {
            if (space == "local")
                return cat({"L[uint((", at, ")>>2)+", to_string(k), "]"});
            if (space == "shared")
                return cat({"S[((", at, ")>>2)+", to_string(k), "]"});
            return cat({"G1(", at, "+", to_string(4 * k), "ul).v"});
        };
        const auto each = [&](const string &start, const auto &line) {
            string text = start;
            for (size_t k = 0; k < group.size(); ++k)
                text += line(k);
            return text;
        };
        const auto fromT = [&](size_t k) { return cat({name(group[k]), "=t[", to_string(k), "];"}); };
        if (size == 32 && space == "global" && group.size() == 4 && !store)
            return each("{uvec4 t=G4(" + at + ").v;", fromT) + "}";
        if (size == 32) {
            if (store)
                return each("", [&](size_t k) { return cat({word(k), "=", value(group[k]), ";"}); });
            return each(each("{uvec4 t;", [&](size_t k) { return cat({"t[", to_string(k), "]=", word(k), ";"}); }), fromT) + "}";
        }
        if (size == 16 && group.size() > 1) {
            if (store) {
                for (size_t k = 0; k < group.size() / 2; ++k)
                    out += cat({word(k), "=", low16(group[2 * k]), "|(", value(group[2 * k + 1], 16), "<<16);"});
                return out;
            }
            out = "{uvec2 t;";
            for (size_t k = 0; k < group.size() / 2; ++k)
                out += cat({"t[", to_string(k), "]=", word(k), ";"});
            return each(out, [&](size_t k) { return cat({name(group[k]), "=t[", to_string(k / 2), "]", k & 1 ? ">>16" : "&0xffffu", ";"}); }) + "}";
        }
        if (group.size() != 1)
            unknown(x);
        const string &one = group[0];
        if (size == 64 && space == "global" && !store)
            return cat({"{uvec2 t=G8(", at, ").v;", name(one), "=packUint2x32(t);}"});
        if (size == 16 && space == "global")
            return store ? cat({"G2(", at, ").v=uint16_t(", value(one, 16), ");"}) : cat({name(one), "=uint(G2(", at, ").v);"});
        if (size != 8 && size != 16)
            unknown(x);
        const bool shared = space == "shared";
        const string where = shared ? "S[t>>2]" : "G1(t&~3ul).v", kind = shared ? "uint" : "uint64_t";
        const string shift = cat({"(uint(t)&", to_string(4 - size / 8), "u)*8u"}), mask = size == 8 ? "0xffu" : "0xffffu";
        if (store)
            return cat({"{", kind, " t=", at, ";uint b=", shift, ";atomicAnd(", where, ",~(", mask, "<<b));atomicOr(", where, ",(", value(one, 16),
                        "&", mask, ")<<b);}"});
        return cat({"{", kind, " t=", at, ";", name(one), "=bitfieldExtract(", where, ",int(", shift, "),", to_string(size), ");}"});
    }

    // How a conversion or integer operation is written: %v value, %i int, %s sign-extended 16 bits, %l low 16 bits and
    // %w value of 64 bits, each followed by the number of the operand.
    string fill(string_view pattern, const string *a)
    {
        string out;
        for (size_t i = 0; i < pattern.size(); ++i) {
            if (pattern[i] != '%') {
                out += pattern[i];
                continue;
            }
            const char how = pattern[++i];
            const string &arg = a[pattern[++i] - '0'];
            out += how == 'v' ? value(arg) : how == 'i' ? signed_(arg) : how == 's' ? signed16(arg) : how == 'l' ? low16(arg) : value(arg, 64);
        }
        return out;
    }

    string result(const Instruction &x, const Parts &p)
    {
        static const std::map<string, const char *, std::less<>> known = {
            {"cvt.rn.f32.s32", "I(float(%i0))"}, {"cvt.rn.f32.u32", "I(float(%v0))"}, {"cvt.f32.f16", "I(float(h(%v0)))"},
            {"cvt.rn.f16.f32", "u(float16_t(F(%v0)))"}, {"cvt.rn.f16.s32", "u(float16_t(%i0))"},
            {"cvt.ftz.sat.f32.f32", "I(min(max(F(%v0),0.),1.))"}, {"cvt.rmi.ftz.f32.f32", "I(floor(F(%v0)))"},
            {"cvt.rzi.f32.f32", "I(trunc(F(%v0)))"}, {"cvt.rzi.ftz.s32.f32", "uint(int(F(%v0)))"},
            {"cvt.rmi.s32.f16", "uint(int(floor(float(h(%v0)))))"}, {"cvt.rni.s32.f16", "uint(int(roundEven(float(h(%v0)))))"},
            {"cvt.rni.f16.f16", "u(roundEven(h(%v0)))"}, {"cvt.rni.ftz.s32.f32", "uint(int(roundEven(F(%v0))))"},
            {"cvt.rni.ftz.u32.f32", "f2u(roundEven(F(%v0)))"}, {"cvt.rpi.ftz.s32.f32", "uint(int(ceil(F(%v0))))"},
            {"cvt.rzi.ftz.u32.f32", "f2u(F(%v0))"}, {"cvt.s64.s32", "uint64_t(int64_t(%i0))"}, {"cvt.u64.u32", "uint64_t(%v0)"},
            {"cvt.u16.u32", "%v0&0xffffu"}, {"cvt.u32.u16", "%v0&0xffffu"}, {"cvt.s32.s16", "uint(%s0)"},
            {"cvt.u16.u64", "uint(%w0)&0xffffu"}, {"cvt.u64.u16", "uint64_t(%l0)"},
            {"mul.wide.s32", "uint64_t(int64_t(%i0)*int64_t(%i1))"}, {"mul.wide.u32", "uint64_t(%v0)*uint64_t(%v1)"},
            {"mul.wide.u16", "%l0*%l1"}, {"mul.wide.s16", "uint(%s0*%s1)"},
            {"mul.hi.s32", "uint(int((int64_t(%i0)*int64_t(%i1))>>32))"}, {"mul.hi.u16", "(%l0*%l1)>>16"},
            {"div.s32", "uint(%i0/%i1)"}, {"div.u16", "%l0/%l1"}, {"shr.s16", "uint(%s0>>min(%v1,15u))&0xffffu"},
            {"shr.u16", "%l0>>%v1"}, {"shr.s32", "uint(%i0>>min(%v1,31u))"}, {"min.s32", "uint(min(%i0,%i1))"},
            {"max.s32", "uint(max(%i0,%i1))"}, {"min.u32", "uint(min(%v0,%v1))"}, {"max.u32", "uint(max(%v0,%v1))"},
            {"bfi.b32", "bitfieldInsert(%v1,%v0,int(%v2),int(%v3))"}, {"bfind.shiftamt.u32", "uint(findMSB(%v0)<0?-1:31-findMSB(%v0))"},
            {"mad.lo.s32", "%v0*%v1+%v2"}, {"not.b32", "~%v0"}};
        static const std::map<string, const char *, std::less<>> floats = {
            {"add", "{0}+{1}"}, {"sub", "{0}-{1}"}, {"mul", "{0}*{1}"}, {"div", "{0}/{1}"}, {"abs", "abs({0})"}, {"neg", "-{0}"},
            {"min", "min({0},{1})"}, {"max", "max({0},{1})"}, {"fma", "fma({0},{1},{2})"}, {"ex2", "exp2({0})"}, {"lg2", "log2({0})"},
            {"rcp", "1/{0}"}, {"rsqrt", "inversesqrt({0})"}, {"sqrt", "sqrt({0})"}, {"tanh", "tanh({0})"}};
        static const std::map<string, const char *, std::less<>> compare = {{"lt", "<"}, {"gt", ">"}, {"ge", ">="}, {"le", "<="}, {"eq", "=="}, {"ne", "!="}};
        // True if the opposite is false.
        static const std::map<string, const char *, std::less<>> unordered = {{"equ", "!="}, {"leu", ">"}, {"geu", "<"}, {"gtu", "<="}, {"ltu", ">="}, {"neu", "=="}};
        static const std::map<string, const char *, std::less<>> signs = {{"add", "+"}, {"sub", "-"}, {"mul", "*"}, {"xor", "^"}, {"and", "&"}, {"or", "|"}};

        const string &op = x.op, &kind = p.back();
        const string *a = x.args.data() + 1;
        const size_t count = x.args.size() - 1;
        const int size = kind == "pred" || kind == "f16x2" ? 0 : int(integer(kind.substr(1)));
        std::vector<string> real;
        if (kind[0] == 'f')
            for (size_t i = 0; i < count; ++i)
                real.push_back(cat({kind == "f16x2" ? "H(" : kind == "f32" ? "F(" : "h(", value(a[i]), ")"}));
        if (op == "mov.pred")
            return integer(a[0]) ? "true" : "false";
        if (p[0] == "mov" || p[0] == "cvta")
            return value(a[0], size);
        if (op == "cvt.rn.f16x2.f32") // the first operand is the upper half
            return cat({"packFloat2x16(f16vec2(float16_t(F(", value(a[1]), ")),float16_t(F(", value(a[0]), "))))"});
        if (p[0] == "cvt") {
            const auto found = known.find(op);
            if (found == known.end())
                unknown(x);
            return fill(found->second, a);
        }
        if (p[0] == "setp") {
            string sides[2];
            for (int i = 0; i < 2; ++i)
                sides[i] = kind == "s32" ? signed_(a[i]) : kind == "s16" ? signed16(a[i]) : !real.empty() ? real[size_t(i)] : size == 16 ? low16(a[i]) : value(a[i], size);
            const auto ordered = compare.find(p[1]);
            if (ordered != compare.end())
                return sides[0] + ordered->second + sides[1];
            const auto found = unordered.find(p[1]);
            if (found == unordered.end())
                unknown(x);
            return cat({"!(", sides[0], found->second, sides[1], ")"});
        }
        if (p[0] == "set" && p.size() == 4 && p[2] == "u32" && p[3] == "f16x2") {
            const char *test = p[1] == "gt" ? "greaterThan" : p[1] == "lt" ? "lessThan" : p[1] == "ge" ? "greaterThanEqual"
                             : p[1] == "le" ? "lessThanEqual" : p[1] == "eq" ? "equal" : nullptr;
            if (!test)
                unknown(x);
            return cat({"packUint2x16(u16vec2(mix(uvec2(0u),uvec2(0xffffu),", test, "(", real.at(0), ",", real.at(1), "))))"});
        }
        if (p[0] == "selp")
            return cat({name(a[2]), "?", value(a[0], size), ":", value(a[1], size)});
        if (kind == "pred") {
            if (p[0] == "not")
                return "!" + name(a[0]);
            const char *sign = p[0] == "and" ? "&&" : p[0] == "or" ? "||" : p[0] == "xor" ? "^^" : nullptr;
            if (!sign)
                unknown(x);
            return cat({name(a[0]), sign, name(a[1])});
        }
        if (op == "shfl.sync.bfly.b32") {
            const string from = value(a[0]);
            return swap(from, "(lane^" + value(a[1]) + ")");
        }
        if (!real.empty()) {
            if (op == "add.rz.ftz.f32")
                return cat({"I(addrz(", real.at(0), ",", real.at(1), "))"});
            if (op == "mul.rm.ftz.f32" || op == "mul.rp.ftz.f32")
                return cat({"I(mul", p[1], "(", real.at(0), ",", real.at(1), "))"});
            bool limited = false;
            for (size_t i = 1; i + 1 < p.size(); ++i) {
                limited = limited || p[i] == "sat";
                if (p[i] != "ftz" && p[i] != "rn" && p[i] != "approx" && p[i] != "sat")
                    unknown(x);
            }
            const auto found = floats.find(p[0]);
            if (found == floats.end())
                unknown(x);
            string number = quoted(found->second, real);
            if (limited)
                number = "clamp0(" + number + ")";
            return cat({kind == "f16x2" ? "U(" : kind == "f32" ? "I(" : "u(", number, ")"});
        }
        const auto found = known.find(op);
        if (found != known.end())
            return fill(found->second, a);
        if ((p[0] == "shl" || p[0] == "shr") && size >= 32) {
            const string shifted = cat({value(a[0], size), p[0] == "shl" ? "<<" : ">>", "int(", value(a[1]), ")"});
            if (!isRegister(a[1]))
                return shifted;
            if (size != 32)
                unknown(x);
            return cat({"(", value(a[1]), ">31u?0u:", shifted, ")"});
        }
        const auto sign = signs.find(p[0]);
        if (sign != signs.end() && (p.size() == 2 || p[1] == "lo")) {
            const string both = cat({value(a[0], size), sign->second, value(a[1], size)});
            return size == 16 && (p[0] == "add" || p[0] == "sub" || p[0] == "mul") ? "(" + both + ")&0xffffu" : both;
        }
        unknown(x);
    }

    string convert(const Instruction &x)
    {
        const string &op = x.op;
        const Parts p = split(op, '.');
        const std::vector<string> &args = x.args;
        if (!x.pred.empty())
            unknown(x);
        if (op == "ret" || op == "exit")
            return "";
        if (op == "bar.sync")
            return "memoryBarrierShared();barrier();";
        if (p[0] == "tex" || p[0] == "tld4")
            return texture(x, p);
        if (p[0] == "sust")
            return storeImage(x, p);
        if (p[0] == "ld" || p[0] == "st")
            return memory(x, p);
        if (op == "atom.global.min.s64") {
            atomics_ = true;
            return cat({"atomicMin(A8(", address(args.at(1), 64), ").v,int64_t(", value(args.at(2), 64), "));"});
        }
        if (args.empty())
            unknown(x);
        if (p[0] == "vote") { // only ever the member mask of a shuffle
            for (const Instruction &y : entry_.code)
                if (y.args != args && std::find(y.args.begin(), y.args.end(), args[0]) != y.args.end() &&
                    (!startsWith(y.op, "shfl") || y.args.back() != args[0]))
                    unknown(x);
            return "";
        }
        const std::vector<string> targets = split(args[0], '|');
        const string target(strip(targets[0]));
        if (op == "shfl.sync.down.b32") {
            const int64_t n = integer(args.at(2));
            const string by = "lane+" + to_string(n) + "u";
            string out;
            if (targets.size() > 1)
                out = name(string(strip(targets[1]))) + "=" + by + "<32u;";
            const string to = name(target), from = value(args[1]);
            return out + cat({to, "=", swap(from, n == 1 ? "min(" + by + ",31u)" : cat({"(", by, "<32u?", by, ":lane)"})), ";"});
        }
        if (p[0] == "mov" && args[0][0] == '{') {
            const std::vector<string> halves = items(args[0]);
            if (endsWith(op, "64"))
                return cat({"{uvec2 t=unpackUint2x32(", value(args.at(1), 64), ");", name(halves.at(0)), "=t.x;", name(halves.at(1)), "=t.y;}"});
            return cat({"{uint t=", value(args.at(1)), ";", name(halves.at(0)), "=t&0xffffu;", name(halves.at(1)), "=t>>16;}"});
        }
        if (args.size() < 2)
            unknown(x);
        if (p[0] == "mov" && args[1][0] == '{') {
            const std::vector<string> halves = items(args[1]);
            return cat({name(args[0]), "=", low16(halves.at(0)), "|(", value(halves.at(1), 16), "<<16);"});
        }
        const string to = name(target);
        return cat({to, "=", result(x, p), ";"});
    }

    std::vector<string> structured();
};

// Rebuilds if, else and do-while from jumps.
std::vector<string> ImageShader::structured()
{
    using Block = std::vector<Instruction>;
    std::vector<Block> blocks;
    std::vector<std::pair<string, size_t>> labels;
    bool open = false;
    const auto isJump = [](const Instruction &x) { return startsWith(x.op, "bra"); };
    const auto isEnd = [](const Instruction &x) { return x.op == "ret" || x.op == "exit"; };
    for (const Instruction &x : entry_.code) {
        if (x.op == "label") {
            labels.emplace_back(x.label, blocks.size());
            blocks.emplace_back();
            open = true;
            continue;
        }
        if (!open)
            blocks.emplace_back();
        blocks.back().push_back(x);
        open = !isJump(x) && !isEnd(x);
    }
    const auto labelled = [&](const string &label) {
        for (const auto &entry : labels)
            if (entry.first == label)
                return entry.second;
        throw Error("PTX jumps to a missing label");
    };
    const auto last = [&](size_t i) { return blocks.at(i).empty() ? nullptr : &blocks[i].back(); };
    const auto follow = [&](size_t i) -> std::vector<size_t> {
        const Instruction *x = last(i);
        if (x && isJump(*x)) {
            std::vector<size_t> to{labelled(x->args.at(0))};
            if (!x->pred.empty())
                to.push_back(i + 1);
            return to;
        }
        return x && isEnd(*x) ? std::vector<size_t>() : std::vector<size_t>{i + 1};
    };
    std::map<size_t, size_t> fall;
    bool backwards = false;
    for (size_t i = 0; i < blocks.size(); ++i)
        for (size_t to : follow(i))
            backwards = backwards || to <= i;
    if (backwards) {
        // A block placed after the one it jumps to is not always a loop: if there is none, sort the blocks.
        std::vector<int> state(blocks.size());
        std::vector<size_t> order;
        bool loop = false;
        std::vector<std::pair<size_t, size_t>> stack{{0, 0}};
        state[0] = 1;
        while (!stack.empty()) {
            const size_t i = stack.back().first;
            const std::vector<size_t> next = follow(i);
            if (stack.back().second == next.size()) {
                state[i] = 2;
                order.push_back(i);
                stack.pop_back();
                continue;
            }
            const size_t to = next[stack.back().second++];
            if (state.at(to) == 1) {
                loop = true;
            } else if (!state[to]) {
                state[to] = 1;
                stack.emplace_back(to, 0);
            }
        }
        if (!loop) {
            std::reverse(order.begin(), order.end());
            std::map<size_t, size_t> places;
            for (size_t i = 0; i < order.size(); ++i)
                places[order[i]] = i;
            for (size_t i : order)
                if (follow(i).size() == 2)
                    fall[places[i]] = places.at(follow(i)[1]);
            for (size_t i : order) {
                const Instruction *x = last(i);
                if (x && (isJump(*x) || isEnd(*x)))
                    continue;
                const auto label = std::find_if(labels.begin(), labels.end(), [&](const auto &entry) { return entry.second == i + 1; });
                if (label == labels.end())
                    throw Error("PTX runs on into nothing");
                Instruction jump;
                jump.op = "bra";
                jump.args = {label->first};
                blocks[i].push_back(std::move(jump));
            }
            std::vector<Block> sorted;
            for (size_t i : order)
                sorted.push_back(std::move(blocks[i]));
            blocks = std::move(sorted);
            std::vector<std::pair<string, size_t>> kept;
            for (const auto &entry : labels)
                if (places.count(entry.second))
                    kept.emplace_back(entry.first, places[entry.second]);
            labels = std::move(kept);
        }
    }
    const size_t end = blocks.size();
    std::vector<std::vector<size_t>> after;
    std::map<size_t, size_t> back;
    for (size_t i = 0; i < end; ++i) {
        const Instruction *x = last(i);
        if (x && isJump(*x)) {
            const size_t to = labelled(x->args.at(0));
            if (to <= i) {
                if (x->pred.empty())
                    throw Error("a loop without a condition");
                back[i] = to;
                after.push_back({i + 1});
            } else if (!x->pred.empty()) {
                after.push_back({to, fall.count(i) ? fall[i] : i + 1});
            } else {
                after.push_back({to});
            }
        } else {
            after.push_back({x && isEnd(*x) ? end : i + 1});
        }
    }
    // Where the paths out of a block meet again: the nearest block on all of them.
    std::vector<std::set<size_t>> meets(end + 1);
    meets[end] = {end};
    for (size_t i = end; i--;) {
        meets[i] = meets.at(after[i][0]);
        if (after[i].size() > 1) {
            std::set<size_t> both;
            const std::set<size_t> &other = meets.at(after[i][1]);
            std::set_intersection(meets[i].begin(), meets[i].end(), other.begin(), other.end(), std::inserter(both, both.end()));
            meets[i] = std::move(both);
        }
        meets[i].insert(i);
    }
    std::vector<string> out;
    constexpr size_t none = ~size_t(0);
    const std::function<void(size_t, size_t, size_t)> emit = [&](size_t i, size_t stop, size_t loop) {
        while (i != stop) {
            const auto isLatch = [&](const auto &entry) { return entry.second == i; };
            const auto latch = std::find_if(back.begin(), back.end(), isLatch);
            if (latch != back.end() && i != loop) {
                if (std::count_if(back.begin(), back.end(), isLatch) != 1)
                    throw Error("a loop with two ends");
                const size_t next = after[latch->first][0];
                out.push_back("do{");
                emit(i, next, i);
                const Instruction *x = last(latch->first);
                out.push_back(cat({"}while(", x->neg ? "!" : "", name(x->pred), ");"}));
                i = next;
                continue;
            }
            for (const Instruction &x : blocks.at(i))
                if (!isJump(x))
                    out.push_back(convert(x));
            if (after[i].size() == 1) {
                i = after[i][0];
                continue;
            }
            const Instruction *x = last(i);
            const size_t yes = after[i][0], no = after[i][1];
            const auto first = meets[i].begin();
            size_t meet = *first == i ? *std::next(first) : *first;
            const string condition = (x->neg ? "!" : "") + name(x->pred);
            if (stop != end && meet > stop)
                meet = stop;
            if (yes != meet) {
                out.push_back("if(" + condition + "){");
                emit(yes, meet, loop);
                if (no != meet) {
                    out.push_back("}else{");
                    emit(no, meet, loop);
                }
            } else {
                out.push_back("if(!(" + condition + ")){");
                emit(no, meet, loop);
            }
            out.push_back("}");
            i = meet;
        }
    };
    emit(0, end, none);
    return out;
}

// Every thread has to reach a barrier, so a lane exchange inside a branch is moved out of it.
std::vector<string> liftSwaps(const std::vector<string> &lines)
{
    std::vector<string> out;
    std::vector<std::optional<string>> open;
    for (const string &line : lines) {
        if (line.find("swap(") != string::npos && !open.empty()) {
            for (const auto &branch : open)
                if (!branch)
                    throw Error("a lane exchange inside a loop");
            out.insert(out.end(), open.size(), "}");
            out.push_back(line);
            for (const auto &branch : open)
                out.push_back("if(" + *branch + "){");
            continue;
        }
        if (line == "}else{") {
            if (open.back())
                open.back() = "!(" + *open.back() + ")";
        } else if (startsWith(line, "if(") && endsWith(line, "){")) {
            open.push_back(line.substr(3, line.size() - 5));
        } else if (line == "do{") {
            open.push_back(std::nullopt);
        } else if (line == "}" || startsWith(line, "}while(")) {
            open.pop_back();
        }
        out.push_back(line);
    }
    return out;
}

string ImageShader::build()
{
    const std::vector<string> body = liftSwaps(structured());
    string text = HEAD;
    text += "#extension GL_EXT_shader_image_load_formatted : require\n";
    if (atomics_)
        text += "#extension GL_EXT_shader_atomic_int64 : require\n";
    text += cat({"layout(local_size_x=", to_string(threads_), ") in;\n", BUFFERS});
    if (atomics_)
        text += "layout(buffer_reference,std430,buffer_reference_align=8) buffer A8{int64_t v;};\n";
    int binding = 0;
    for (int64_t at : textures_)
        text += cat({"layout(set=0,binding=", to_string(binding++), ") uniform ", isInteger(at) ? "u" : "", "sampler2D T", to_string(at), ";\n"});
    for (int64_t at : images_)
        text += cat({"layout(set=0,binding=", to_string(binding++), ") writeonly uniform ", isInteger(at) ? "u" : "", "image2D O", to_string(at), ";\n"});
    text += cat({"layout(push_constant) uniform P{uint64_t params;};\nshared uint S[", to_string(std::max(sharedSize_, 16u) / 4), "];\n", CASTS,
                 IMAGE_HELPERS, swaps_ ? SWAP_HELPER : "", "void main(){\ntid=gl_LocalInvocationIndex;lane=tid&31u;\n"});
    std::vector<std::pair<string, std::vector<string>>> kinds;
    for (const string &reg : order_) {
        const auto type = entry_.regs.find(reg);
        if (type == entry_.regs.end())
            throw Error("PTX uses an undeclared register " + reg);
        const string kind = glslType(type->second);
        auto found = std::find_if(kinds.begin(), kinds.end(), [&](const auto &entry) { return entry.first == kind; });
        if (found == kinds.end())
            found = kinds.insert(kinds.end(), {kind, {}});
        found->second.push_back(name(reg));
    }
    for (const auto &[kind, names] : kinds)
        for (size_t k = 0; k < names.size(); ++k)
            text += cat({k % 40 ? "," : kind + " ", names[k], k % 40 == 39 || k + 1 == names.size() ? ";\n" : ""});
    for (size_t i = 0; i < body.size(); ++i)
        text += cat({i ? "\n" : "", body[i]});
    return text + "\n}\n";
}

} // namespace

string imageShader(const Entry &entry, uint32_t width, uint32_t threads, const std::map<int, int> &formats)
{
    return ImageShader(entry, width, threads, formats).build();
}

void exactFloats(Words &spirv)
{
    size_t place = 5;
    std::vector<uint32_t> results;
    std::set<uint32_t> marked;
    for (size_t at = 5; at < spirv.size();) {
        const uint32_t op = spirv[at] & 0xFFFF, length = spirv[at] >> 16;
        if (!length || length > spirv.size() - at)
            throw Error("damaged SPIR-V");
        if (op == 71 || op == 72) { // OpDecorate, OpMemberDecorate
            place = at + length;
            if (op == 71 && spirv[at + 2] == 42)
                marked.insert(spirv[at + 1]);
        } else if (op == 127 || op == 129 || op == 131 || op == 133 || op == 136) { // OpFNegate, OpFAdd, OpFSub, OpFMul, OpFDiv
            results.push_back(spirv[at + 2]);
        }
        at += length;
    }
    Words extra;
    for (uint32_t result : results)
        if (!marked.count(result))
            extra.insert(extra.end(), {3u << 16 | 71, result, 42u});
    spirv.insert(spirv.begin() + ptrdiff_t(place), extra.begin(), extra.end());
}

} // namespace usvk::setup::ptx
