#pragma once

#include <string>

// 四位密码缓冲与校验。演示程序，密码明文保存在内存里。
class PasswordGate {
public:
    static constexpr int kLen = 4;
    static constexpr int kGranted = 1;
    static constexpr int kDenied = 2;

    void inputDigit(char d);
    void backspace();
    void clear();

    // 0 = 输入中，1 = 正确，2 = 错误。
    int state() const { return state_; }
    const std::string& entered() const { return buf_; }

private:
    bool verify() const;

    std::string buf_;
    std::string password_ = "1234";
    int state_ = 0;
};
