/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the Elastic License
 * 2.0 and the following additional limitation. Functionality enabled by the
 * files subject to the Elastic License 2.0 may only be used in production when
 * invoked by an Elasticsearch process with a license key installed that permits
 * use of machine learning features. You may not use this file except in
 * compliance with the Elastic License 2.0 and the foregoing additional
 * limitation.
 */

#include <core/CJsonStateRestoreTraverser.h>

#include <boost/test/unit_test.hpp>

#include <sstream>
#include <string>
#include <utility>
#include <vector>

BOOST_AUTO_TEST_SUITE(CJsonStateRestoreTraverserTest)

namespace {

bool traverse2ndLevel(ml::core::CStateRestoreTraverser& traverser) {
    BOOST_REQUIRE_EQUAL(std::string("level2A"), traverser.name());
    BOOST_REQUIRE_EQUAL(std::string("3.14"), traverser.value());
    BOOST_TEST_REQUIRE(!traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(traverser.next());
    BOOST_REQUIRE_EQUAL(std::string("level2B"), traverser.name());
    BOOST_REQUIRE_EQUAL(std::string("z"), traverser.value());
    BOOST_TEST_REQUIRE(!traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(!traverser.next());

    return true;
}

bool traverse1stLevel1(ml::core::CStateRestoreTraverser& traverser) {
    BOOST_REQUIRE_EQUAL(std::string("level1A"), traverser.name());
    BOOST_REQUIRE_EQUAL(std::string("a"), traverser.value());
    BOOST_TEST_REQUIRE(!traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(traverser.next());
    BOOST_REQUIRE_EQUAL(std::string("level1B"), traverser.name());
    BOOST_REQUIRE_EQUAL(std::string("25"), traverser.value());
    BOOST_TEST_REQUIRE(!traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(traverser.next());
    BOOST_REQUIRE_EQUAL(std::string("level1C"), traverser.name());
    BOOST_TEST_REQUIRE(traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(traverser.traverseSubLevel(&traverse2ndLevel));
    BOOST_TEST_REQUIRE(!traverser.next());

    return true;
}

bool traverse1stLevel2(ml::core::CStateRestoreTraverser& traverser) {
    BOOST_REQUIRE_EQUAL(std::string("level1A"), traverser.name());
    BOOST_REQUIRE_EQUAL(std::string("a"), traverser.value());
    BOOST_TEST_REQUIRE(!traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(traverser.next());
    BOOST_REQUIRE_EQUAL(std::string("level1B"), traverser.name());
    BOOST_REQUIRE_EQUAL(std::string("25"), traverser.value());
    BOOST_TEST_REQUIRE(!traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(traverser.next());
    BOOST_REQUIRE_EQUAL(std::string("level1C"), traverser.name());
    BOOST_TEST_REQUIRE(traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(traverser.traverseSubLevel(&traverse2ndLevel));
    BOOST_TEST_REQUIRE(traverser.next());
    BOOST_REQUIRE_EQUAL(std::string("level1D"), traverser.name());
    BOOST_REQUIRE_EQUAL(std::string("afterAscending"), traverser.value());
    BOOST_TEST_REQUIRE(!traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(!traverser.next());

    return true;
}

bool traverse2ndLevelEmpty(ml::core::CStateRestoreTraverser& traverser) {
    BOOST_TEST_REQUIRE(traverser.name().empty());
    BOOST_TEST_REQUIRE(traverser.value().empty());
    BOOST_TEST_REQUIRE(!traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(!traverser.next());

    return true;
}

bool traverse1stLevel3(ml::core::CStateRestoreTraverser& traverser) {
    BOOST_REQUIRE_EQUAL(std::string("level1A"), traverser.name());
    BOOST_REQUIRE_EQUAL(std::string("a"), traverser.value());
    BOOST_TEST_REQUIRE(!traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(traverser.next());
    BOOST_REQUIRE_EQUAL(std::string("level1B"), traverser.name());
    BOOST_REQUIRE_EQUAL(std::string("25"), traverser.value());
    BOOST_TEST_REQUIRE(!traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(traverser.next());
    BOOST_REQUIRE_EQUAL(std::string("level1C"), traverser.name());
    BOOST_TEST_REQUIRE(traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(traverser.traverseSubLevel(&traverse2ndLevelEmpty));
    BOOST_TEST_REQUIRE(traverser.next());
    BOOST_REQUIRE_EQUAL(std::string("level1D"), traverser.name());
    BOOST_REQUIRE_EQUAL(std::string("afterAscending"), traverser.value());
    BOOST_TEST_REQUIRE(!traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(!traverser.next());

    return true;
}

bool traverse1stLevel4(ml::core::CStateRestoreTraverser& traverser) {
    BOOST_REQUIRE_EQUAL(std::string("level1A"), traverser.name());
    BOOST_REQUIRE_EQUAL(std::string("a"), traverser.value());
    BOOST_TEST_REQUIRE(!traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(traverser.next());
    BOOST_REQUIRE_EQUAL(std::string("level1B"), traverser.name());
    BOOST_REQUIRE_EQUAL(std::string("25"), traverser.value());
    BOOST_TEST_REQUIRE(!traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(traverser.next());
    BOOST_REQUIRE_EQUAL(std::string("level1C"), traverser.name());
    BOOST_TEST_REQUIRE(traverser.hasSubLevel());
    // For this test we ignore the contents of the sub-level
    BOOST_TEST_REQUIRE(!traverser.next());

    return true;
}
}

BOOST_AUTO_TEST_CASE(testRestore1) {
    std::string json("{\"_source\":{\"level1A\":\"a\",\"level1B\":\"25\",\"level1C\":{\"level2A\":\"3.14\",\"level2B\":\"z\"}}}");

    std::istringstream strm(json);

    ml::core::CJsonStateRestoreTraverser traverser(strm);

    BOOST_REQUIRE_EQUAL(std::string("_source"), traverser.name());
    BOOST_TEST_REQUIRE(traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(traverser.traverseSubLevel(&traverse1stLevel1));
    BOOST_TEST_REQUIRE(!traverser.next());
}

BOOST_AUTO_TEST_CASE(testRestore2) {
    std::string json("{\"_source\":{\"level1A\":\"a\",\"level1B\":\"25\",\"level1C\":{\"level2A\":\"3.14\",\"level2B\":\"z\"},\"level1D\":"
                     "\"afterAscending\"}}");
    std::istringstream strm(json);

    ml::core::CJsonStateRestoreTraverser traverser(strm);

    BOOST_REQUIRE_EQUAL(std::string("_source"), traverser.name());
    BOOST_TEST_REQUIRE(traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(traverser.traverseSubLevel(&traverse1stLevel2));
    BOOST_TEST_REQUIRE(!traverser.next());
}

BOOST_AUTO_TEST_CASE(testRestore3) {
    std::string json("{\"_source\":{\"level1A\":\"a\",\"level1B\":\"25\",\"level1C\":{},\"level1D\":\"afterAscending\"}}");
    std::istringstream strm(json);

    ml::core::CJsonStateRestoreTraverser traverser(strm);

    BOOST_REQUIRE_EQUAL(std::string("_source"), traverser.name());
    BOOST_TEST_REQUIRE(traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(traverser.traverseSubLevel(&traverse1stLevel3));
    BOOST_TEST_REQUIRE(!traverser.next());
}

BOOST_AUTO_TEST_CASE(testRestore4) {
    std::string json("{\"_source\":{\"level1A\":\"a\",\"level1B\":\"25\",\"level1C\":{\"level2A\":\"3.14\",\"level2B\":\"z\"}}}");
    std::istringstream strm(json);

    ml::core::CJsonStateRestoreTraverser traverser(strm);

    BOOST_REQUIRE_EQUAL(std::string("_source"), traverser.name());
    BOOST_TEST_REQUIRE(traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(traverser.traverseSubLevel(&traverse1stLevel4));
    BOOST_TEST_REQUIRE(!traverser.next());
}

BOOST_AUTO_TEST_CASE(testParsingBooleanFields) {
    // Even though the parser doesn't handle boolean fields it should not hiccup over them
    std::string json =
        std::string("{\"_index\" : \"categorization-test\", \"_type\" : \"categorizerState\",") +
        std::string("\"_id\" : \"1\",  \"_version\" : 2, \"found\" : true, ") +
        std::string("\"_source\":{\"a\" :\"1\"}");

    std::istringstream strm(json);

    ml::core::CJsonStateRestoreTraverser traverser(strm);

    BOOST_REQUIRE_EQUAL(std::string("_index"), traverser.name());
    BOOST_REQUIRE_EQUAL(std::string("categorization-test"), traverser.value());
    BOOST_TEST_REQUIRE(traverser.next());
    BOOST_REQUIRE_EQUAL(std::string("_type"), traverser.name());
    BOOST_REQUIRE_EQUAL(std::string("categorizerState"), traverser.value());
    BOOST_TEST_REQUIRE(traverser.next());
    BOOST_REQUIRE_EQUAL(std::string("_id"), traverser.name());
    BOOST_REQUIRE_EQUAL(std::string("1"), traverser.value());
    BOOST_TEST_REQUIRE(traverser.next());
    BOOST_REQUIRE_EQUAL(std::string("_version"), traverser.name());
    BOOST_REQUIRE_EQUAL(std::string("2"), traverser.value());
    BOOST_TEST_REQUIRE(traverser.next());
    BOOST_REQUIRE_EQUAL(std::string("found"), traverser.name());
    BOOST_REQUIRE_EQUAL(std::string("true"), traverser.value());
    BOOST_TEST_REQUIRE(traverser.next());
    BOOST_REQUIRE_EQUAL(std::string("_source"), traverser.name());
    BOOST_TEST_REQUIRE(traverser.hasSubLevel());
}

BOOST_AUTO_TEST_CASE(testRestore1IgnoreArrays) {
    std::string json("{\"_source\":{\"level1A\":\"a\",\"someArray\":[42],\"level1B\":\"25\",\"level1C\":{\"level2A\":\"3.14\",\"level2B\":\"z\"}}}");
    std::istringstream strm(json);

    ml::core::CJsonStateRestoreTraverser traverser(strm);

    BOOST_REQUIRE_EQUAL(std::string("_source"), traverser.name());
    BOOST_TEST_REQUIRE(traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(traverser.traverseSubLevel(&traverse1stLevel1));
    BOOST_TEST_REQUIRE(!traverser.next());
}

BOOST_AUTO_TEST_CASE(testRestore1IgnoreArraysNested) {
    std::string json("{\"_source\":{\"level1A\":\"a\",\"someArray\":[{\"nestedArray\":[42]}],\"level1B\":\"25\",\"level1C\":{\"level2A\":"
                     "\"3.14\",\"level2B\":\"z\"}}}");
    std::istringstream strm(json);

    ml::core::CJsonStateRestoreTraverser traverser(strm);

    BOOST_REQUIRE_EQUAL(std::string("_source"), traverser.name());
    BOOST_TEST_REQUIRE(traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(traverser.traverseSubLevel(&traverse1stLevel1));
    BOOST_TEST_REQUIRE(!traverser.next());
}

BOOST_AUTO_TEST_CASE(testKeys) {

    // The parser is fed one character at a time, so each key arrives in
    // parts and the final part is empty. Check we get the right name for
    // different kinds of key. In particular, this must not look at the
    // contents of the final part: with a standard library which checks its
    // preconditions that is an error.

    const std::vector<std::pair<std::string, std::string>> expected{
        {"a", "1"},
        {"bb", "2"},
        {"k\"q", "3"},
        {"\"start", "4"},
        {"end\"", "5"},
        {"longer_key_with_underscores_and_digits_0123456789", "6"}};

    std::ostringstream json;
    json << "{\"_source\":{";
    for (std::size_t i = 0; i < expected.size(); ++i) {
        std::string key;
        for (char c : expected[i].first) {
            if (c == '"') {
                key += '\\';
            }
            key += c;
        }
        json << (i == 0 ? "" : ",") << '"' << key << "\":\"" << expected[i].second << '"';
    }
    json << "}}";

    std::istringstream strm(json.str());

    ml::core::CJsonStateRestoreTraverser traverser(strm);

    BOOST_REQUIRE_EQUAL(std::string("_source"), traverser.name());
    BOOST_TEST_REQUIRE(traverser.hasSubLevel());
    BOOST_TEST_REQUIRE(traverser.traverseSubLevel([&](ml::core::CStateRestoreTraverser& traverser_) {
        for (std::size_t i = 0; i < expected.size(); ++i) {
            BOOST_REQUIRE_EQUAL(expected[i].first, traverser_.name());
            BOOST_REQUIRE_EQUAL(expected[i].second, traverser_.value());
            BOOST_TEST_REQUIRE(!traverser_.hasSubLevel());
            BOOST_REQUIRE_EQUAL(i + 1 < expected.size(), traverser_.next());
        }
        return true;
    }));
    BOOST_TEST_REQUIRE(!traverser.next());
}

BOOST_AUTO_TEST_SUITE_END()
