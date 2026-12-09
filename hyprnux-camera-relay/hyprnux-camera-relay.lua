global <const> *
-- Hyprnux (hyprnux-camera-relay package): Discord and guvcview, started from
-- the application menu, run through hide-raw-camera and list Hyprnux Camera,
-- not the raw camera nodes (README.md of the package).
-- Installed as /usr/share/hyprnux/hyprland.d/60-hyprnux-camera-relay.lua
--
-- Menus (the shell, its launcher, Settings) find an application by its
-- desktop file id in the applications/ folders of XDG_DATA_HOME, then of
-- XDG_DATA_DIRS in order: the first file of an id wins. This package's
-- discord.desktop and guvcview.desktop live in one folder per application
-- under /usr/share/hyprnux/camera-relay/. Each folder goes first in
-- XDG_DATA_DIRS, ahead of the folders defaults/env.lua puts there
-- (/usr/share among them), only while the application's own entry is
-- installed: no menu entry for an application that is not there. No file of
-- another package is changed. The session start exports XDG_DATA_DIRS to
-- systemd and D-Bus (defaults/session.lua), so the shell's menu follows it
-- from the next session on.
-- One account can keep the plain entry: a copy of
-- /usr/share/applications/<app>.desktop in ~/.local/share/applications/
-- comes before every folder of XDG_DATA_DIRS.
--
-- This file never raises: the session loads it at login, and a menu detail
-- is not worth an error banner. On any failure (an older base without
-- lib.env, a failing hl.env) the menus keep the applications' own entries,
-- and one "warn" step says why in hyprnux.report_text().

if hyprnux == nil then return end

local SELF = "/usr/share/hyprnux/hyprland.d/60-hyprnux-camera-relay.lua"
local SHARE = "/usr/share/hyprnux/camera-relay"
local APPS = { "discord", "guvcview" }

local ok, err = pcall(function()
    local first = {}
    for _, app in ipairs(APPS) do
        local entry = io.open("/usr/share/applications/" .. app .. ".desktop", "r")
        if entry then
            entry:close()
            first[#first + 1] = SHARE .. "/" .. app
        end
    end
    if #first > 0 then
        hyprnux.lib.env.prepend_path("XDG_DATA_DIRS", first)
    end
end)
if not ok then
    pcall(function()
        hyprnux.steps[#hyprnux.steps + 1] = { phase = "packages", kind = "dir", id = SELF,
            status = "warn", detail = "menus keep the plain entries: " .. tostring(err) }
    end)
end
