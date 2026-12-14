//
//  twin_bindings_test.cpp
//  snicholls-core
//
//  Copyright 2010-2026 Saxon Herschel Nicholls
//
//  Tests for <snicholls/core/twin/twin_bindings.hpp>: making by name at the three levels, the default, unknown names as
//  errors, the handle's checks and ownership, and the kit over every binding.
//

#include <snicholls/core/twin/twin_bindings.hpp>

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

using namespace snicholls;

int destroyed = 0;

struct shape {
    virtual ~shape() = default;
    static constexpr std::string_view twin_name() noexcept { return "shape"; }
    [[nodiscard]] virtual int sides() const = 0;
};
struct square final : shape {
    ~square() override { ++destroyed; }
    [[nodiscard]] int sides() const override { return 4; }
};
struct triangle final : shape {
    [[nodiscard]] int sides() const override { return 3; }
};

struct clock_face {
    virtual ~clock_face() = default;
    static constexpr std::string_view twin_name() noexcept { return "clock_face"; }
    [[nodiscard]] virtual int hours() const = 0;
};
struct twelve final : clock_face {
    [[nodiscard]] int hours() const override { return 12; }
};

using shapes = twin_bindings<shape, named<"square", square>, named<"triangle", triangle>>;
using faces = twin_bindings<clock_face, named<"twelve", twelve>>;
using table = twin_table<shapes, faces>;

static_assert(shapes::interface_name == "shape" && shapes::count == 2 && shapes::default_name == "square");
static_assert(shapes::names[1] == "triangle");
static_assert(std::is_same_v<shapes::implementation_t<"triangle">, triangle> && std::is_same_v<shapes::implementation_at_t<0>, square>);
static_assert(shapes::contains("triangle") && shapes::contains("") && !shapes::contains("hexagon"));
static_assert(std::is_same_v<table::interface_t<"clock_face">, clock_face> && std::is_same_v<table::bindings_t<"shape">, shapes>);
static_assert(table::count == 2 && table::interface_names[0] == "shape");
static_assert(!std::is_copy_constructible_v<twin_handle> && std::is_nothrow_move_constructible_v<twin_handle>);

TEST(TwinBindings, BothNamesAtCompileTimeNeedNoLookup)
{
    EXPECT_EQ((table::make<"shape", "triangle">()->sides()), 3);
    EXPECT_EQ((shapes::make<"square">()->sides()), 4);
    EXPECT_EQ(shapes::make_default()->sides(), 4);
}

TEST(TwinBindings, TheImplementationByARunTimeName)
{
    const std::string from_config = "triangle";
    auto t = table::make<"shape">(from_config);
    ASSERT_TRUE(t.is_ok());
    EXPECT_EQ((*t)->sides(), 3);
    auto d = table::make<"shape">("");
    ASSERT_TRUE(d.is_ok());
    EXPECT_EQ((*d)->sides(), 4);   // an empty name is the default
}

TEST(TwinBindings, AnUnknownNameIsAnErrorNeverTheDefault)
{
    EXPECT_EQ(table::make<"shape">("hexagon").unwrap_err_unchecked().code, twin_errc::unknown_implementation);
    EXPECT_EQ(table::make<"shape">("Square").unwrap_err_unchecked().code, twin_errc::unknown_implementation);
    EXPECT_EQ(table::make(twin_key{"circle", ""}).unwrap_err_unchecked().code, twin_errc::unknown_interface);
    EXPECT_EQ(table::make(twin_key{"shape", "hexagon"}).unwrap_err_unchecked().code, twin_errc::unknown_implementation);
    EXPECT_EQ(table::make_from_text("shape:Hexagon").unwrap_err_unchecked().code, twin_errc::bad_key_text);
}

TEST(TwinBindings, BothNamesAtRunTimeGiveAHandle)
{
    twin_handle h;
    {
        const basic_twin_key<std::string> key{"shape", "triangle"};   // the caller's strings, gone after this block
        auto made = table::make(key);
        ASSERT_TRUE(made.is_ok());
        h = std::move(made).unwrap_unchecked();
    }
    EXPECT_TRUE(static_cast<bool>(h));
    EXPECT_EQ(h.key(), (twin_key{"shape", "triangle"}));                // the bound names, not the caller's
    EXPECT_EQ(h.as<shape>().unwrap_unchecked()->sides(), 3);
    EXPECT_EQ((table::as<"shape">(h).unwrap_unchecked()->sides()), 3);
    EXPECT_EQ(h.as<clock_face>().unwrap_err_unchecked().code, twin_errc::wrong_interface);

    auto face = table::make_from_text("clock_face");
    ASSERT_TRUE(face.is_ok());
    EXPECT_EQ(face.unwrap_unchecked().key().second, "twelve");
    EXPECT_EQ(face.unwrap_unchecked().as<clock_face>().unwrap_unchecked()->hours(), 12);
}

TEST(TwinBindings, AHandleOwnsWhatItHoldsAndCanGiveItUp)
{
    destroyed = 0;
    {
        auto h = table::make(twin_key{"shape", "square"}).unwrap();
        EXPECT_EQ(destroyed, 0);
    }
    EXPECT_EQ(destroyed, 1);   // destroyed as the interface it was made as

    auto h = table::make(twin_key{"shape", ""}).unwrap();
    EXPECT_EQ(h.release_as<clock_face>().unwrap_err_unchecked().code, twin_errc::wrong_interface);
    EXPECT_TRUE(static_cast<bool>(h));   // unchanged by a refusal
    std::unique_ptr<shape> mine = h.release_as<shape>().unwrap();
    EXPECT_FALSE(static_cast<bool>(h));
    EXPECT_EQ(h.as<shape>().unwrap_err_unchecked().code, twin_errc::empty_handle);
    EXPECT_EQ(mine->sides(), 4);
    mine.reset();
    EXPECT_EQ(destroyed, 2);
    EXPECT_EQ(twin_handle().as<shape>().unwrap_err_unchecked().code, twin_errc::empty_handle);
}

TEST(TwinBindings, ForEachVisitsEveryBindingInOrder)
{
    std::vector<std::string> seen;
    shapes::for_each([&]<typename Impl>(std::type_identity<Impl>, std::string_view name) {
        seen.push_back(std::string(name) + "=" + std::to_string(Impl().sides()));
    });
    EXPECT_EQ(seen, (std::vector<std::string>{"square=4", "triangle=3"}));
}

TEST(TwinBindings, TheKitRunsOnEveryBindingMadeByName)
{
    const auto fail = check_every_binding<shapes>([]<typename Impl>(std::type_identity<Impl>, std::string_view, std::unique_ptr<shape> made) {
        std::vector<std::string> out;
        if (made->sides() < 4)
            out.emplace_back("fewer than four sides");
        return out;
    });
    EXPECT_EQ(fail, (std::vector<std::string>{"triangle: fewer than four sides"}));
}

} // namespace
