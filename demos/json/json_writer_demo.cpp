//
//  json_writer_demo.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Demo for <snicholls/core/json/json_writer.hpp>: a record written straight into a string. Exits non-zero if the text is
//

//  not the text documented.

#include <snicholls/core/json/json_writer.hpp>

#include <cstdio>
#include <string>

namespace {

using namespace snicholls;

//! [writer]
// A record, written as it is named: no tree is built, and the writer keeps one bit of state
std::string quote_record(std::string_view symbol, double bid, double ask, std::uint64_t sequence)
{
    std::string out;
    json_writer w(out);
    w.begin_object()
        .member("symbol", symbol)
        .member("bid", bid)
        .member("ask", ask)
        .member("sequence", sequence)
        .key("venues").begin_array().value("XASX").value("CXA").end_array()
        .end_object();
    return out;
}

// The number form on its own, at compile time: the bytes nlohmann::json writes
static_assert(json_double(1.0).view() == "1.0" && json_double(0.6512).view() == "0.6512" && json_double(1e20).view() == "1e+20");
//! [writer]

} // namespace

int main()
{
    std::printf("snicholls-core json writer demo\n");
    const std::string record = quote_record("AUDUSD", 0.6512, 0.6514, 42);
    std::printf("  %s\n", record.c_str());
    std::string escaped;
    json_writer(escaped).string("tab\there, quote\", euro \xe2\x82\xac");
    std::printf("  %s\n", escaped.c_str());
    const bool ok = record == R"({"symbol":"AUDUSD","bid":0.6512,"ask":0.6514,"sequence":42,"venues":["XASX","CXA"]})" &&
                    escaped == "\"tab\\there, quote\\\", euro \xe2\x82\xac\"";
    std::printf(ok ? "json writer demo: ok\n" : "json writer demo: FAILED\n");
    return ok ? 0 : 1;
}
