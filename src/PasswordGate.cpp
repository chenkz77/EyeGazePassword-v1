#include "PasswordGate.h"

#include <cstddef>

void PasswordGate::inputDigit(char d)
{
    if (state_ != 0)
        return;
    if (d < '0' || d > '9')
        return;

    if (buf_.size() < static_cast<size_t>(kLen))
        buf_.push_back(d);
    if (buf_.size() == static_cast<size_t>(kLen))
        state_ = verify() ? kGranted : kDenied;
}

void PasswordGate::backspace()
{
    if (state_ != 0)
        return;
    if (!buf_.empty())
        buf_.pop_back();
}

void PasswordGate::clear()
{
    buf_.clear();
    state_ = 0;
}

bool PasswordGate::verify() const
{
    return buf_ == password_;
}
