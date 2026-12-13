//
//  json_conformance_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/interfaces/json_conformance.hpp>: the reference passes; a model with each fault is caught,
//

//  and the kit says which.

#include <snicholls/core/interfaces/json_conformance.hpp>

#include <snicholls/core/json/json_value.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

namespace {

using namespace snicholls;

// The reference with one fault put in: the kit must name it
template <int Fault>
struct faulty : basic_json_value {
    using basic_json_value::basic_json_value;
    faulty() = default;
    faulty(basic_json_value v) : basic_json_value(std::move(v)) {}   // NOLINT(google-explicit-constructor)
    static faulty object() { return faulty(basic_json_value::object()); }
    static faulty array() { return faulty(basic_json_value::array()); }
    static faulty parse(const std::string& text)
    {
        if (Fault == 1 && text == "[1,]")
            return faulty(basic_json_value::parse("[1]"));                          // takes a trailing comma
        if (Fault == 2 && text == "7")
            return faulty(basic_json_value(std::int64_t{7}));                       // an unsigned read as signed
        return faulty(basic_json_value::parse(text));
    }
    std::string dump() const
    {
        std::string out = basic_json_value::dump();
        if (Fault == 3 && out == "1.0")
            out = "1";                                                              // a double written as an integer
        return out;
    }
    std::size_t size() const { return Fault == 4 && is_null() ? 1 : basic_json_value::size(); }
};

bool names(const std::vector<std::string>& failures, std::string_view part)
{
    return std::any_of(failures.begin(), failures.end(), [&](const std::string& f) { return f.find(part) != std::string::npos; });
}

TEST(InterfacesJsonConformance, TheReferencePasses)
{
    for (const std::string& failure : check_json_value<basic_json_value>())
        ADD_FAILURE() << failure;
    EXPECT_TRUE(check_json_value<faulty<0>>().empty());                             // and the reference under another name
}

TEST(InterfacesJsonConformance, EachFaultIsCaughtAndNamed)
{
    EXPECT_TRUE(names(check_json_value<faulty<1>>(), "not JSON, but read: [[1,]]"));
    EXPECT_TRUE(names(check_json_value<faulty<2>>(), "an integer without a sign is unsigned"));
    EXPECT_TRUE(names(check_json_value<faulty<3>>(), "round trip: 1.0"));
    EXPECT_TRUE(names(check_json_value<faulty<4>>(), "size: 0 for null"));
    EXPECT_EQ(check_json_value<faulty<1>>().size(), std::size_t{1});                // one fault, one line
}

} // namespace
