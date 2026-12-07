/*
    Copyright 2016-2026 melonDS team

    This file is part of melonDS.

    melonDS is free software: you can redistribute it and/or modify it under
    the terms of the GNU General Public License as published by the Free
    Software Foundation, either version 3 of the License, or (at your option)
    any later version.

    melonDS is distributed in the hope that it will be useful, but WITHOUT ANY
    WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
    FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

    You should have received a copy of the GNU General Public License along
    with melonDS. If not, see http://www.gnu.org/licenses/.
*/

#include "McpControlServer.h"

#include <algorithm>
#include <cstring>
#include <vector>

#include <QBuffer>
#include <QHostAddress>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QMutexLocker>
#include <QPainter>

#include "OpenGLSupport.h"
#include "EmuInstance.h"
#include "EmuThread.h"
#include "Window.h"
#include "main.h"
#include "version.h"
#include "NDS.h"
#include "ARM.h"
#include "GPU.h"
#include "Platform.h"

extern EmuInstance* emuInstances[];

using namespace melonDS;
using melonDS::Platform::Log;
using melonDS::Platform::LogLevel;

namespace
{
constexpr qsizetype kMaxLineBufferBytes = 4 * 1024 * 1024;
constexpr int kErrParse = -32700;
constexpr int kErrInvalidRequest = -32600;
constexpr int kErrMethodNotFound = -32601;
constexpr int kErrInvalidParams = -32602;
constexpr int kErrNotActive = -32001;
constexpr int kErrHardcoreBlocked = -32002;
constexpr int kErrOperationFailed = -32003;

bool parseU32Param(const QJsonValue& val, u32& out)
{
    if (val.isDouble())
    {
        double d = val.toDouble(-1.0);
        if (d < 0.0 || d > 4294967295.0)
            return false;
        out = static_cast<u32>(d);
        return true;
    }
    if (val.isString())
    {
        QString s = val.toString().trimmed();
        bool ok = false;
        uint parsed = s.toUInt(&ok, 0);
        if (!ok)
            return false;
        out = static_cast<u32>(parsed);
        return true;
    }
    return false;
}

bool decodeHexBytes(const QString& hexStr, std::vector<u8>& out)
{
    QString cleaned = hexStr;
    cleaned.remove(' ');
    cleaned.remove('\t');
    cleaned.remove('\n');
    cleaned.remove('\r');
    if (cleaned.startsWith("0x", Qt::CaseInsensitive))
        cleaned = cleaned.mid(2);

    if (cleaned.isEmpty() || (cleaned.size() % 2) != 0)
        return false;

    QByteArray raw = QByteArray::fromHex(cleaned.toLatin1());
    if (raw.size() != cleaned.size() / 2)
        return false;

    out.assign(reinterpret_cast<const u8*>(raw.constData()),
               reinterpret_cast<const u8*>(raw.constData()) + raw.size());
    return true;
}

QString encodeHexUpper(const u8* data, size_t len)
{
    QByteArray raw(reinterpret_cast<const char*>(data), static_cast<qsizetype>(len));
    return QString::fromLatin1(raw.toHex().toUpper());
}

int buttonIndexFromName(const QString& name)
{
    for (int i = 0; i < 12; i++)
    {
        if (name.compare(EmuInstance::buttonNames[i], Qt::CaseInsensitive) == 0)
            return i;
    }
    return -1;
}

QJsonObject cpuRegistersToJson(const ARM& cpu)
{
    QJsonObject obj;
    QJsonArray regs;
    for (int i = 0; i < 16; i++)
    {
        regs.append(QString("0x%1").arg(cpu.R[i], 8, 16, QChar('0')).toUpper());
    }
    obj["r"] = regs;
    obj["sp"] = QString("0x%1").arg(cpu.R[13], 8, 16, QChar('0')).toUpper();
    obj["lr"] = QString("0x%1").arg(cpu.R[14], 8, 16, QChar('0')).toUpper();
    obj["pc"] = QString("0x%1").arg(cpu.R[15], 8, 16, QChar('0')).toUpper();
    obj["cpsr"] = QString("0x%1").arg(cpu.CPSR, 8, 16, QChar('0')).toUpper();
    return obj;
}
} // namespace

McpControlServer::McpControlServer(int port, QObject* parent)
    : QObject(parent)
{
    server = new QTcpServer(this);
    connect(server, &QTcpServer::newConnection, this, &McpControlServer::onNewConnection);

    if (server->listen(QHostAddress::LocalHost, static_cast<quint16>(port)))
    {
        Log(LogLevel::Info, "[MCP] Control server listening on 127.0.0.1:%d\n", server->serverPort());
    }
    else
    {
        Log(LogLevel::Warn, "[MCP] Failed to listen on 127.0.0.1:%d: %s\n",
            port, server->errorString().toUtf8().constData());
    }
}

McpControlServer::~McpControlServer()
{
    for (auto it = clientBuffers.begin(); it != clientBuffers.end(); ++it)
    {
        QTcpSocket* sock = it.key();
        sock->disconnect(this);
        sock->close();
        sock->deleteLater();
    }
    clientBuffers.clear();

    if (server)
    {
        server->close();
    }
}

EmuInstance* McpControlServer::getEmuInstance() const
{
    return emuInstances[0];
}

void McpControlServer::onNewConnection()
{
    while (server->hasPendingConnections())
    {
        QTcpSocket* socket = server->nextPendingConnection();
        clientBuffers.insert(socket, QByteArray());
        connect(socket, &QTcpSocket::readyRead, this, &McpControlServer::onClientReadyRead);
        connect(socket, &QTcpSocket::disconnected, this, &McpControlServer::onClientDisconnected);
    }
}

void McpControlServer::onClientDisconnected()
{
    QTcpSocket* socket = qobject_cast<QTcpSocket*>(sender());
    if (!socket)
        return;

    clientBuffers.remove(socket);
    socket->deleteLater();
}

void McpControlServer::onClientReadyRead()
{
    QTcpSocket* socket = qobject_cast<QTcpSocket*>(sender());
    if (!socket)
        return;

    QByteArray& buf = clientBuffers[socket];
    buf.append(socket->readAll());

    if (buf.size() > kMaxLineBufferBytes)
    {
        sendError(socket, QJsonValue::Null, kErrInvalidRequest, "Request exceeds maximum buffer size");
        buf.clear();
        socket->disconnectFromHost();
        return;
    }

    int nlIdx = -1;
    while ((nlIdx = buf.indexOf('\n')) != -1)
    {
        QByteArray line = buf.left(nlIdx).trimmed();
        buf.remove(0, nlIdx + 1);
        if (!line.isEmpty())
            processLine(socket, line);
    }
}

void McpControlServer::sendResponse(QTcpSocket* socket, const QJsonValue& id, const QJsonValue& result)
{
    QJsonObject resp;
    resp["jsonrpc"] = "2.0";
    resp["id"] = id;
    resp["result"] = result;
    QByteArray data = QJsonDocument(resp).toJson(QJsonDocument::Compact);
    data.append('\n');
    socket->write(data);
    socket->flush();
}

void McpControlServer::sendError(QTcpSocket* socket, const QJsonValue& id, int code, const QString& message)
{
    QJsonObject err;
    err["code"] = code;
    err["message"] = message;

    QJsonObject resp;
    resp["jsonrpc"] = "2.0";
    resp["id"] = id;
    resp["error"] = err;
    QByteArray data = QJsonDocument(resp).toJson(QJsonDocument::Compact);
    data.append('\n');
    socket->write(data);
    socket->flush();
}

void McpControlServer::processLine(QTcpSocket* socket, const QByteArray& line)
{
    QJsonParseError parseErr;
    QJsonDocument doc = QJsonDocument::fromJson(line, &parseErr);
    if (parseErr.error != QJsonParseError::NoError || !doc.isObject())
    {
        sendError(socket, QJsonValue::Null, kErrParse, QString("Parse error: %1").arg(parseErr.errorString()));
        return;
    }

    QJsonObject req = doc.object();
    QJsonValue id = req.contains("id") ? req.value("id") : QJsonValue::Null;
    QString method = req.value("method").toString();
    if (method.isEmpty())
    {
        sendError(socket, id, kErrInvalidRequest, "Missing method");
        return;
    }

    QJsonObject params = req.value("params").toObject();
    int errCode = 0;
    QString errMsg;
    QJsonObject result = dispatch(method, params, errCode, errMsg);
    if (errCode != 0)
        sendError(socket, id, errCode, errMsg);
    else
        sendResponse(socket, id, result);
}

QJsonObject McpControlServer::dispatch(const QString& method, const QJsonObject& params, int& errCode, QString& errMsg)
{
    if (method == "get_status") return handleGetStatus(errCode, errMsg);
    if (method == "load_rom") return handleLoadRom(params, errCode, errMsg);
    if (method == "pause") return handlePause(errCode, errMsg);
    if (method == "resume") return handleResume(errCode, errMsg);
    if (method == "reset") return handleReset(errCode, errMsg);
    if (method == "set_speed") return handleSetSpeed(params, errCode, errMsg);
    if (method == "step_frames") return handleStepFrames(params, errCode, errMsg);
    if (method == "step_action") return handleStepAction(params, errCode, errMsg);
    if (method == "read_memory") return handleReadMemory(params, errCode, errMsg);
    if (method == "read_memory_batch") return handleReadMemoryBatch(params, errCode, errMsg);
    if (method == "write_memory") return handleWriteMemory(params, errCode, errMsg);
    if (method == "search_memory") return handleSearchMemory(params, errCode, errMsg);
    if (method == "get_registers") return handleGetRegisters(params, errCode, errMsg);
    if (method == "save_state") return handleSaveState(params, errCode, errMsg);
    if (method == "load_state") return handleLoadState(params, errCode, errMsg);
    if (method == "undo_state_load") return handleUndoStateLoad(errCode, errMsg);
    if (method == "inject_input") return handleInjectInput(params, errCode, errMsg);
    if (method == "clear_input") return handleClearInput(errCode, errMsg);
    if (method == "take_screenshot") return handleTakeScreenshot(params, errCode, errMsg);

    errCode = kErrMethodNotFound;
    errMsg = QString("Unknown method: %1").arg(method);
    return {};
}

QJsonObject McpControlServer::handleGetStatus(int& errCode, QString& errMsg)
{
    EmuInstance* inst = getEmuInstance();
    if (!inst)
    {
        errCode = kErrNotActive;
        errMsg = "Emulator instance not initialized";
        return {};
    }

    EmuThread* thread = inst->getEmuThread();
    bool active = thread->emuIsActive();
    bool running = thread->emuIsRunning();

    u32 frameCount = 0;
    bool lidClosed = false;
    int consoleType = inst->consoleType;
    bool cartInserted = false;
    bool gbaCartInserted = false;

    if (active && inst->nds)
    {
        thread->runOnEmuThread([&]() {
            NDS* nds = inst->nds;
            if (nds)
            {
                frameCount = nds->NumFrames;
                lidClosed = nds->IsLidClosed();
                consoleType = nds->ConsoleType;
                cartInserted = nds->NDSCartSlot.GetCart() != nullptr;
                gbaCartInserted = nds->GBACartSlot.GetCart() != nullptr;
            }
        });
    }

    u32 pressedMask = 0;
    bool touchActive = false;
    int touchX = 0, touchY = 0;
    inst->getMcpInputState(pressedMask, touchActive, touchX, touchY);

    QJsonArray pressedButtons;
    for (int i = 0; i < 12; i++)
    {
        if (pressedMask & (1u << i))
            pressedButtons.append(EmuInstance::buttonNames[i]);
    }

    QJsonObject mcpInput;
    mcpInput["buttons"] = pressedButtons;
    mcpInput["touch_active"] = touchActive;
    mcpInput["touch_x"] = touchX;
    mcpInput["touch_y"] = touchY;

    QJsonObject res;
    res["version"] = MELONDS_VERSION;
    res["active"] = active;
    res["running"] = running;
    res["paused"] = active && !running;
    res["frame_count"] = static_cast<qint64>(frameCount);
    res["fps"] = inst->curFPS;
    res["console_type"] = (consoleType == 1) ? "DSi" : "DS";
    res["rom_name"] = QString::fromStdString(inst->baseROMName);
    res["rom_dir"] = QString::fromStdString(inst->baseROMDir);
    res["cart_inserted"] = cartInserted;
    res["gba_cart_inserted"] = gbaCartInserted;
    res["lid_closed"] = lidClosed;
    res["hardcore_mode"] = inst->hardcoreActive();
    res["fast_forward"] = inst->fastForwardToggled;
    res["limit_fps"] = inst->doLimitFPS;
    res["mcp_input"] = mcpInput;
    return res;
}

QJsonObject McpControlServer::handleLoadRom(const QJsonObject& params, int& errCode, QString& errMsg)
{
    EmuInstance* inst = getEmuInstance();
    MainWindow* win = inst ? inst->getMainWindow() : nullptr;
    if (!inst || !win)
    {
        errCode = kErrNotActive;
        errMsg = "Emulator window not available";
        return {};
    }

    QString path = params.value("path").toString();
    if (path.isEmpty())
    {
        errCode = kErrInvalidParams;
        errMsg = "Missing 'path' parameter";
        return {};
    }

    bool boot = params.contains("boot") ? params.value("boot").toBool(true) : true;
    const QStringList file = win->splitArchivePath(path, true);

    EmuThread* thread = inst->getEmuThread();
    QString loadErr;
    int ok = 0;
    if (boot)
    {
        ok = thread->bootROM(file, loadErr);
        if (ok)
            thread->emuRun();
    }
    else
    {
        ok = thread->insertCart(file, false, loadErr);
    }

    if (!ok)
    {
        errCode = kErrOperationFailed;
        errMsg = loadErr.isEmpty() ? QString("Failed to load ROM: %1").arg(path) : loadErr;
        return {};
    }

    QJsonObject res;
    res["ok"] = true;
    res["path"] = path;
    res["booted"] = boot;
    return res;
}

QJsonObject McpControlServer::handlePause(int& errCode, QString& errMsg)
{
    EmuInstance* inst = getEmuInstance();
    if (!inst || !inst->getEmuThread()->emuIsActive())
    {
        errCode = kErrNotActive;
        errMsg = "Emulation is not active";
        return {};
    }

    inst->getEmuThread()->emuPause();
    QJsonObject res;
    res["ok"] = true;
    res["paused"] = true;
    return res;
}

QJsonObject McpControlServer::handleResume(int& errCode, QString& errMsg)
{
    EmuInstance* inst = getEmuInstance();
    if (!inst || !inst->getEmuThread()->emuIsActive())
    {
        errCode = kErrNotActive;
        errMsg = "Emulation is not active";
        return {};
    }

    inst->getEmuThread()->emuUnpause();
    QJsonObject res;
    res["ok"] = true;
    res["running"] = true;
    return res;
}

QJsonObject McpControlServer::handleReset(int& errCode, QString& errMsg)
{
    EmuInstance* inst = getEmuInstance();
    if (!inst || !inst->getEmuThread()->emuIsActive())
    {
        errCode = kErrNotActive;
        errMsg = "Emulation is not active";
        return {};
    }

    inst->getEmuThread()->emuReset();
    QJsonObject res;
    res["ok"] = true;
    return res;
}

QJsonObject McpControlServer::handleSetSpeed(const QJsonObject& params, int& errCode, QString& errMsg)
{
    EmuInstance* inst = getEmuInstance();
    if (!inst)
    {
        errCode = kErrNotActive;
        errMsg = "Emulator instance not initialized";
        return {};
    }

    if (params.contains("fast_forward"))
        inst->fastForwardToggled = params.value("fast_forward").toBool(false);
    if (params.contains("limit_fps"))
        inst->doLimitFPS = params.value("limit_fps").toBool(true);

    QJsonObject res;
    res["ok"] = true;
    res["fast_forward"] = inst->fastForwardToggled;
    res["limit_fps"] = inst->doLimitFPS;
    return res;
}

namespace
{
bool isValidMemoryDomain(const QString& domain)
{
    return domain == "arm9" || domain == "arm7" || domain == "main_ram" || domain == "dtcm" || domain == "itcm";
}
} // namespace

bool McpControlServer::readMemoryRange(NDS* nds, u32 address, int length, const QString& domain, std::vector<u8>& buf, QString& innerErr)
{
    if (!nds)
    {
        innerErr = "NDS core not available";
        return false;
    }
    if (domain == "dtcm" && !nds->ARM9.DTCM)
    {
        innerErr = "ARM9 DTCM is not allocated";
        return false;
    }

    buf.assign(static_cast<size_t>(length), 0);
    for (int i = 0; i < length; i++)
    {
        u32 addr = address + static_cast<u32>(i);
        if (domain == "arm9")
        {
            if (addr < nds->ARM9.ITCMSize)
                buf[i] = nds->ARM9.ITCM[addr & (ITCMPhysicalSize - 1)];
            else if (nds->ARM9.DTCM && (addr & nds->ARM9.DTCMMask) == nds->ARM9.DTCMBase)
                buf[i] = nds->ARM9.DTCM[addr & (DTCMPhysicalSize - 1)];
            else
                buf[i] = nds->ARM9Read8(addr);
        }
        else if (domain == "arm7")
        {
            buf[i] = nds->ARM7Read8(addr);
        }
        else if (domain == "main_ram")
        {
            buf[i] = nds->MainRAM[addr & nds->MainRAMMask];
        }
        else if (domain == "dtcm")
        {
            buf[i] = nds->ARM9.DTCM[addr & (DTCMPhysicalSize - 1)];
        }
        else // itcm
        {
            buf[i] = nds->ARM9.ITCM[addr & (ITCMPhysicalSize - 1)];
        }
    }
    return true;
}

u32 McpControlServer::runDeterministicFrames(EmuInstance* inst, int count)
{
    u32 frameCount = 0;
    inst->getEmuThread()->runOnEmuThread([&]() {
        NDS* nds = inst->nds;
        if (!nds)
            return;

        for (int i = 0; i < count; i++)
        {
            inst->inputProcess();
            nds->SetKeyMask(inst->inputMask);

            bool mcpTouch = false;
            int mcpX = 0, mcpY = 0;
            {
                QMutexLocker locker(&inst->mcpInputLock);
                mcpTouch = inst->mcpTouchActive;
                mcpX = inst->mcpTouchX;
                mcpY = inst->mcpTouchY;
            }
            if (mcpTouch)
                nds->TouchScreen(mcpX, mcpY);
            else if (inst->isTouching)
                nds->TouchScreen(inst->touchX, inst->touchY);
            else
                nds->ReleaseScreen();

            inst->syncRTC();
            nds->RunFrame();
            inst->tickMcpInput();
            if (inst->achievements)
                inst->achievements->doFrame();
        }
        inst->drawScreen();
        frameCount = nds->NumFrames;
    });
    return frameCount;
}

QJsonObject McpControlServer::handleStepFrames(const QJsonObject& params, int& errCode, QString& errMsg)
{
    EmuInstance* inst = getEmuInstance();
    if (!inst || !inst->getEmuThread()->emuIsActive())
    {
        errCode = kErrNotActive;
        errMsg = "Emulation is not active";
        return {};
    }
    if (inst->hardcoreActive())
    {
        errCode = kErrHardcoreBlocked;
        errMsg = "Frame stepping is disabled in RetroAchievements Hardcore mode";
        return {};
    }

    int count = params.contains("count") ? params.value("count").toInt(1) : 1;
    if (count < 1 || count > 600)
    {
        errCode = kErrInvalidParams;
        errMsg = "'count' must be between 1 and 600";
        return {};
    }

    EmuThread* thread = inst->getEmuThread();
    if (thread->emuIsRunning())
        thread->emuPause();

    u32 frameCount = runDeterministicFrames(inst, count);

    QJsonObject res;
    res["ok"] = true;
    res["frames_stepped"] = count;
    res["frame_count"] = static_cast<qint64>(frameCount);
    return res;
}

QJsonObject McpControlServer::handleStepAction(const QJsonObject& params, int& errCode, QString& errMsg)
{
    EmuInstance* inst = getEmuInstance();
    if (!inst || !inst->getEmuThread()->emuIsActive())
    {
        errCode = kErrNotActive;
        errMsg = "Emulation is not active";
        return {};
    }
    if (inst->hardcoreActive())
    {
        errCode = kErrHardcoreBlocked;
        errMsg = "Frame stepping is disabled in RetroAchievements Hardcore mode";
        return {};
    }

    int holdFrames = params.contains("hold_frames") ? params.value("hold_frames").toInt(0) : 0;
    int waitFrames = params.contains("wait_frames") ? params.value("wait_frames").toInt(0) : 0;
    if (holdFrames < 0 || holdFrames > 600 || waitFrames < 0 || waitFrames > 600 ||
        (holdFrames + waitFrames) < 1 || (holdFrames + waitFrames) > 1200)
    {
        errCode = kErrInvalidParams;
        errMsg = "'hold_frames' and 'wait_frames' must be in 0..600 with total in 1..1200";
        return {};
    }

    u32 mask = 0;
    bool hasButtons = params.contains("buttons");
    if (hasButtons)
    {
        QJsonArray btnArr = params.value("buttons").toArray();
        for (const QJsonValue& v : btnArr)
        {
            int idx = buttonIndexFromName(v.toString());
            if (idx < 0)
            {
                errCode = kErrInvalidParams;
                errMsg = QString("Unknown button name: %1").arg(v.toString());
                return {};
            }
            mask |= (1u << idx);
        }
    }

    bool hasTouch = params.contains("touch");
    bool touchRelease = false;
    int tx = 0, ty = 0;
    if (hasTouch)
    {
        QJsonObject touch = params.value("touch").toObject();
        if (touch.value("release").toBool(false))
        {
            touchRelease = true;
        }
        else
        {
            tx = touch.value("x").toInt(-1);
            ty = touch.value("y").toInt(-1);
            if (tx < 0 || tx > 255 || ty < 0 || ty > 191)
            {
                errCode = kErrInvalidParams;
                errMsg = "Touch coordinates must be x in [0,255], y in [0,191]";
                return {};
            }
        }
    }

    EmuThread* thread = inst->getEmuThread();
    if (thread->emuIsRunning())
        thread->emuPause();

    if (hasButtons && mask != 0 && holdFrames > 0)
        inst->setMcpButtons(mask, holdFrames);
    if (hasTouch)
    {
        if (touchRelease)
            inst->setMcpTouch(false, 0, 0, 0);
        else if (holdFrames > 0)
            inst->setMcpTouch(true, tx, ty, holdFrames);
    }

    int totalFrames = holdFrames + waitFrames;
    u32 frameCount = runDeterministicFrames(inst, totalFrames);

    if (params.value("resume_after").toBool(false))
        thread->emuUnpause();

    QJsonObject res;
    res["ok"] = true;
    res["frames_stepped"] = totalFrames;
    res["frame_count"] = static_cast<qint64>(frameCount);
    return res;
}

QJsonObject McpControlServer::handleReadMemory(const QJsonObject& params, int& errCode, QString& errMsg)
{
    EmuInstance* inst = getEmuInstance();
    if (!inst || !inst->getEmuThread()->emuIsActive())
    {
        errCode = kErrNotActive;
        errMsg = "Emulation is not active";
        return {};
    }

    u32 address = 0;
    if (!parseU32Param(params.value("address"), address))
    {
        errCode = kErrInvalidParams;
        errMsg = "Invalid or missing 'address' parameter";
        return {};
    }

    int length = params.value("length").toInt(-1);
    if (length < 1 || length > 65536)
    {
        errCode = kErrInvalidParams;
        errMsg = "'length' must be between 1 and 65536";
        return {};
    }

    QString domain = params.value("domain").toString("arm9").trimmed().toLower();
    if (!isValidMemoryDomain(domain))
    {
        errCode = kErrInvalidParams;
        errMsg = "Invalid 'domain' (expected arm9, arm7, main_ram, dtcm, or itcm)";
        return {};
    }

    std::vector<u8> buf;
    bool ok = true;
    QString innerErr;

    inst->getEmuThread()->runOnEmuThread([&]() {
        ok = readMemoryRange(inst->nds, address, length, domain, buf, innerErr);
    });

    if (!ok)
    {
        errCode = kErrOperationFailed;
        errMsg = innerErr;
        return {};
    }

    QJsonObject res;
    res["address"] = QString("0x%1").arg(address, 8, 16, QChar('0')).toUpper();
    res["domain"] = domain;
    res["length"] = length;
    res["hex"] = encodeHexUpper(buf.data(), buf.size());
    return res;
}

QJsonObject McpControlServer::handleReadMemoryBatch(const QJsonObject& params, int& errCode, QString& errMsg)
{
    EmuInstance* inst = getEmuInstance();
    if (!inst || !inst->getEmuThread()->emuIsActive())
    {
        errCode = kErrNotActive;
        errMsg = "Emulation is not active";
        return {};
    }

    if (!params.contains("reads") || !params.value("reads").isArray())
    {
        errCode = kErrInvalidParams;
        errMsg = "'reads' must be a non-empty array of read descriptors";
        return {};
    }

    QJsonArray readsArr = params.value("reads").toArray();
    if (readsArr.isEmpty() || readsArr.size() > 64)
    {
        errCode = kErrInvalidParams;
        errMsg = "'reads' must contain between 1 and 64 entries";
        return {};
    }

    struct ReadReq
    {
        u32 address;
        int length;
        QString domain;
    };
    std::vector<ReadReq> reqs;
    reqs.reserve(static_cast<size_t>(readsArr.size()));

    for (const QJsonValue& v : readsArr)
    {
        if (!v.isObject())
        {
            errCode = kErrInvalidParams;
            errMsg = "Each entry in 'reads' must be an object";
            return {};
        }
        QJsonObject obj = v.toObject();
        u32 addr = 0;
        if (!parseU32Param(obj.value("address"), addr))
        {
            errCode = kErrInvalidParams;
            errMsg = "Invalid or missing 'address' in batch entry";
            return {};
        }
        int length = obj.value("length").toInt(-1);
        if (length < 1 || length > 65536)
        {
            errCode = kErrInvalidParams;
            errMsg = "'length' must be between 1 and 65536 in batch entry";
            return {};
        }
        QString domain = obj.value("domain").toString("arm9").trimmed().toLower();
        if (!isValidMemoryDomain(domain))
        {
            errCode = kErrInvalidParams;
            errMsg = "Invalid 'domain' in batch entry (expected arm9, arm7, main_ram, dtcm, or itcm)";
            return {};
        }
        reqs.push_back({addr, length, domain});
    }

    std::vector<std::vector<u8>> buffers(reqs.size());
    bool ok = true;
    QString innerErr;

    inst->getEmuThread()->runOnEmuThread([&]() {
        for (size_t i = 0; i < reqs.size(); i++)
        {
            if (!readMemoryRange(inst->nds, reqs[i].address, reqs[i].length, reqs[i].domain, buffers[i], innerErr))
            {
                ok = false;
                return;
            }
        }
    });

    if (!ok)
    {
        errCode = kErrOperationFailed;
        errMsg = innerErr;
        return {};
    }

    QJsonArray results;
    for (size_t i = 0; i < reqs.size(); i++)
    {
        QJsonObject item;
        item["address"] = QString("0x%1").arg(reqs[i].address, 8, 16, QChar('0')).toUpper();
        item["domain"] = reqs[i].domain;
        item["length"] = reqs[i].length;
        item["hex"] = encodeHexUpper(buffers[i].data(), buffers[i].size());
        results.append(item);
    }

    QJsonObject res;
    res["results"] = results;
    return res;
}

QJsonObject McpControlServer::handleWriteMemory(const QJsonObject& params, int& errCode, QString& errMsg)
{
    EmuInstance* inst = getEmuInstance();
    if (!inst || !inst->getEmuThread()->emuIsActive())
    {
        errCode = kErrNotActive;
        errMsg = "Emulation is not active";
        return {};
    }
    if (inst->hardcoreActive())
    {
        errCode = kErrHardcoreBlocked;
        errMsg = "Memory writing is disabled in RetroAchievements Hardcore mode";
        return {};
    }

    u32 address = 0;
    if (!parseU32Param(params.value("address"), address))
    {
        errCode = kErrInvalidParams;
        errMsg = "Invalid or missing 'address' parameter";
        return {};
    }

    std::vector<u8> bytes;
    if (!decodeHexBytes(params.value("hex").toString(), bytes) || bytes.size() > 65536)
    {
        errCode = kErrInvalidParams;
        errMsg = "Invalid 'hex' parameter (must be 1..65536 bytes of hex)";
        return {};
    }

    QString domain = params.value("domain").toString("arm9").trimmed().toLower();
    if (domain != "arm9" && domain != "arm7" && domain != "main_ram" && domain != "dtcm" && domain != "itcm")
    {
        errCode = kErrInvalidParams;
        errMsg = "Invalid 'domain' (expected arm9, arm7, main_ram, dtcm, or itcm)";
        return {};
    }

    bool ok = true;
    QString innerErr;

    inst->getEmuThread()->runOnEmuThread([&]() {
        NDS* nds = inst->nds;
        if (!nds)
        {
            ok = false;
            innerErr = "NDS core not available";
            return;
        }

        if (domain == "dtcm" && !nds->ARM9.DTCM)
        {
            ok = false;
            innerErr = "ARM9 DTCM is not allocated";
            return;
        }

        for (size_t i = 0; i < bytes.size(); i++)
        {
            u32 addr = address + static_cast<u32>(i);
            u8 val = bytes[i];
            if (domain == "arm9")
            {
                if (addr < nds->ARM9.ITCMSize)
                    nds->ARM9.ITCM[addr & (ITCMPhysicalSize - 1)] = val;
                else if (nds->ARM9.DTCM && (addr & nds->ARM9.DTCMMask) == nds->ARM9.DTCMBase)
                    nds->ARM9.DTCM[addr & (DTCMPhysicalSize - 1)] = val;
                else
                    nds->ARM9Write8(addr, val);
            }
            else if (domain == "arm7")
            {
                nds->ARM7Write8(addr, val);
            }
            else if (domain == "main_ram")
            {
                nds->ARM9Write8(0x02000000u | (addr & nds->MainRAMMask), val);
            }
            else if (domain == "dtcm")
            {
                nds->ARM9.DTCM[addr & (DTCMPhysicalSize - 1)] = val;
            }
            else // itcm
            {
                nds->ARM9.ITCM[addr & (ITCMPhysicalSize - 1)] = val;
            }
        }
    });

    if (!ok)
    {
        errCode = kErrOperationFailed;
        errMsg = innerErr;
        return {};
    }

    QJsonObject res;
    res["ok"] = true;
    res["address"] = QString("0x%1").arg(address, 8, 16, QChar('0')).toUpper();
    res["domain"] = domain;
    res["bytes_written"] = static_cast<int>(bytes.size());
    return res;
}

QJsonObject McpControlServer::handleSearchMemory(const QJsonObject& params, int& errCode, QString& errMsg)
{
    EmuInstance* inst = getEmuInstance();
    if (!inst || !inst->getEmuThread()->emuIsActive())
    {
        errCode = kErrNotActive;
        errMsg = "Emulation is not active";
        return {};
    }

    std::vector<u8> pattern;
    if (!decodeHexBytes(params.value("hex").toString(), pattern) || pattern.size() > 256)
    {
        errCode = kErrInvalidParams;
        errMsg = "Invalid 'hex' pattern (must be 1..256 bytes)";
        return {};
    }

    u32 startAddr = 0x02000000u;
    if (params.contains("start_address") && !parseU32Param(params.value("start_address"), startAddr))
    {
        errCode = kErrInvalidParams;
        errMsg = "Invalid 'start_address'";
        return {};
    }

    bool hasEnd = params.contains("end_address");
    u32 endAddr = 0;
    if (hasEnd && !parseU32Param(params.value("end_address"), endAddr))
    {
        errCode = kErrInvalidParams;
        errMsg = "Invalid 'end_address'";
        return {};
    }

    int maxResults = params.value("max_results").toInt(100);
    maxResults = std::clamp(maxResults, 1, 1000);

    QJsonArray matches;
    inst->getEmuThread()->runOnEmuThread([&]() {
        NDS* nds = inst->nds;
        if (!nds || !nds->MainRAM)
            return;

        u32 ramSize = nds->MainRAMMask + 1;
        u32 ramBase = 0x02000000u;
        u32 ramEnd = ramBase + ramSize;

        u32 s = std::clamp(startAddr, ramBase, ramEnd);
        u32 e = hasEnd ? std::clamp(endAddr, s, ramEnd) : ramEnd;
        if (e <= s || (e - s) < pattern.size())
            return;

        u32 startOff = s - ramBase;
        u32 endOff = e - ramBase;
        const u8* ram = nds->MainRAM;
        const size_t patLen = pattern.size();

        for (u32 off = startOff; off <= endOff - patLen; off++)
        {
            if (std::memcmp(ram + off, pattern.data(), patLen) == 0)
            {
                matches.append(QString("0x%1").arg(ramBase + off, 8, 16, QChar('0')).toUpper());
                if (matches.size() >= maxResults)
                    break;
            }
        }
    });

    QJsonObject res;
    res["matches"] = matches;
    res["count"] = matches.size();
    return res;
}

QJsonObject McpControlServer::handleGetRegisters(const QJsonObject& params, int& errCode, QString& errMsg)
{
    EmuInstance* inst = getEmuInstance();
    if (!inst || !inst->getEmuThread()->emuIsActive())
    {
        errCode = kErrNotActive;
        errMsg = "Emulation is not active";
        return {};
    }

    QString cpu = params.value("cpu").toString("both").trimmed().toLower();
    if (cpu != "arm9" && cpu != "arm7" && cpu != "both")
    {
        errCode = kErrInvalidParams;
        errMsg = "Invalid 'cpu' (expected arm9, arm7, or both)";
        return {};
    }

    QJsonObject res;
    inst->getEmuThread()->runOnEmuThread([&]() {
        NDS* nds = inst->nds;
        if (!nds)
            return;
        if (cpu == "arm9" || cpu == "both")
            res["arm9"] = cpuRegistersToJson(nds->ARM9);
        if (cpu == "arm7" || cpu == "both")
            res["arm7"] = cpuRegistersToJson(nds->ARM7);
    });

    return res;
}

QJsonObject McpControlServer::handleSaveState(const QJsonObject& params, int& errCode, QString& errMsg)
{
    EmuInstance* inst = getEmuInstance();
    if (!inst || !inst->getEmuThread()->emuIsActive())
    {
        errCode = kErrNotActive;
        errMsg = "Emulation is not active";
        return {};
    }
    if (inst->hardcoreActive())
    {
        errCode = kErrHardcoreBlocked;
        errMsg = "Savestates are disabled in RetroAchievements Hardcore mode";
        return {};
    }

    std::string filepath;
    if (params.contains("slot"))
    {
        int slot = params.value("slot").toInt(-1);
        if (slot < 1 || slot > 9)
        {
            errCode = kErrInvalidParams;
            errMsg = "'slot' must be between 1 and 9";
            return {};
        }
        filepath = inst->getSavestateName(slot);
    }
    else if (params.contains("path"))
    {
        filepath = params.value("path").toString().toStdString();
    }
    else
    {
        errCode = kErrInvalidParams;
        errMsg = "Provide either 'slot' (1..9) or 'path'";
        return {};
    }

    if (filepath.empty())
    {
        errCode = kErrInvalidParams;
        errMsg = "Resolved savestate path is empty";
        return {};
    }

    int ok = inst->getEmuThread()->saveState(QString::fromStdString(filepath));
    if (!ok)
    {
        errCode = kErrOperationFailed;
        errMsg = QString("Failed to save state to %1").arg(QString::fromStdString(filepath));
        return {};
    }

    QJsonObject res;
    res["ok"] = true;
    res["path"] = QString::fromStdString(filepath);
    return res;
}

QJsonObject McpControlServer::handleLoadState(const QJsonObject& params, int& errCode, QString& errMsg)
{
    EmuInstance* inst = getEmuInstance();
    if (!inst || !inst->getEmuThread()->emuIsActive())
    {
        errCode = kErrNotActive;
        errMsg = "Emulation is not active";
        return {};
    }
    if (inst->hardcoreActive())
    {
        errCode = kErrHardcoreBlocked;
        errMsg = "Savestates are disabled in RetroAchievements Hardcore mode";
        return {};
    }

    std::string filepath;
    if (params.contains("slot"))
    {
        int slot = params.value("slot").toInt(-1);
        if (slot < 1 || slot > 9)
        {
            errCode = kErrInvalidParams;
            errMsg = "'slot' must be between 1 and 9";
            return {};
        }
        filepath = inst->getSavestateName(slot);
    }
    else if (params.contains("path"))
    {
        filepath = params.value("path").toString().toStdString();
    }
    else
    {
        errCode = kErrInvalidParams;
        errMsg = "Provide either 'slot' (1..9) or 'path'";
        return {};
    }

    if (filepath.empty())
    {
        errCode = kErrInvalidParams;
        errMsg = "Resolved savestate path is empty";
        return {};
    }

    int ok = inst->getEmuThread()->loadState(QString::fromStdString(filepath));
    if (!ok)
    {
        errCode = kErrOperationFailed;
        errMsg = QString("Failed to load state from %1").arg(QString::fromStdString(filepath));
        return {};
    }

    QJsonObject res;
    res["ok"] = true;
    res["path"] = QString::fromStdString(filepath);
    return res;
}

QJsonObject McpControlServer::handleUndoStateLoad(int& errCode, QString& errMsg)
{
    EmuInstance* inst = getEmuInstance();
    if (!inst || !inst->getEmuThread()->emuIsActive())
    {
        errCode = kErrNotActive;
        errMsg = "Emulation is not active";
        return {};
    }
    if (inst->hardcoreActive())
    {
        errCode = kErrHardcoreBlocked;
        errMsg = "Savestates are disabled in RetroAchievements Hardcore mode";
        return {};
    }

    inst->getEmuThread()->undoStateLoad();
    QJsonObject res;
    res["ok"] = true;
    return res;
}

QJsonObject McpControlServer::handleInjectInput(const QJsonObject& params, int& errCode, QString& errMsg)
{
    EmuInstance* inst = getEmuInstance();
    if (!inst)
    {
        errCode = kErrNotActive;
        errMsg = "Emulator instance not initialized";
        return {};
    }

    QString mode = params.value("mode").toString("press").trimmed().toLower();
    if (mode != "press" && mode != "hold" && mode != "release")
    {
        errCode = kErrInvalidParams;
        errMsg = "Invalid 'mode' (expected press, hold, or release)";
        return {};
    }

    int frames = params.contains("frames") ? params.value("frames").toInt(6) : 6;
    if (frames < 1 || frames > 600)
    {
        errCode = kErrInvalidParams;
        errMsg = "'frames' must be between 1 and 600";
        return {};
    }

    if (params.contains("buttons"))
    {
        QJsonArray btnArr = params.value("buttons").toArray();
        u32 mask = 0;
        for (const QJsonValue& v : btnArr)
        {
            int idx = buttonIndexFromName(v.toString());
            if (idx < 0)
            {
                errCode = kErrInvalidParams;
                errMsg = QString("Unknown button name: %1").arg(v.toString());
                return {};
            }
            mask |= (1u << idx);
        }

        if (mode == "release")
            inst->releaseMcpButtons(mask);
        else if (mode == "hold")
            inst->setMcpButtons(mask, -1);
        else
            inst->setMcpButtons(mask, frames);
    }

    if (params.contains("touch"))
    {
        QJsonObject touch = params.value("touch").toObject();
        if (touch.value("release").toBool(false))
        {
            inst->setMcpTouch(false, 0, 0, 0);
        }
        else
        {
            int tx = touch.value("x").toInt(-1);
            int ty = touch.value("y").toInt(-1);
            if (tx < 0 || tx > 255 || ty < 0 || ty > 191)
            {
                errCode = kErrInvalidParams;
                errMsg = "Touch coordinates must be x in [0,255], y in [0,191]";
                return {};
            }
            int touchFrames = (mode == "hold") ? -1 : frames;
            inst->setMcpTouch(true, tx, ty, touchFrames);
        }
    }

    if (params.contains("lid"))
    {
        bool lid = params.value("lid").toBool(false);
        if (inst->getEmuThread()->emuIsActive())
        {
            inst->getEmuThread()->runOnEmuThread([&]() {
                if (inst->nds)
                    inst->nds->SetLidClosed(lid);
            });
        }
    }

    u32 pressedMask = 0;
    bool touchActive = false;
    int touchX = 0, touchY = 0;
    inst->getMcpInputState(pressedMask, touchActive, touchX, touchY);

    QJsonArray activeButtons;
    for (int i = 0; i < 12; i++)
    {
        if (pressedMask & (1u << i))
            activeButtons.append(EmuInstance::buttonNames[i]);
    }

    QJsonObject res;
    res["ok"] = true;
    res["buttons"] = activeButtons;
    res["touch_active"] = touchActive;
    res["touch_x"] = touchX;
    res["touch_y"] = touchY;
    return res;
}

QJsonObject McpControlServer::handleClearInput(int& errCode, QString& errMsg)
{
    EmuInstance* inst = getEmuInstance();
    if (!inst)
    {
        errCode = kErrNotActive;
        errMsg = "Emulator instance not initialized";
        return {};
    }

    inst->clearMcpInput();
    QJsonObject res;
    res["ok"] = true;
    return res;
}

QJsonObject McpControlServer::handleTakeScreenshot(const QJsonObject& params, int& errCode, QString& errMsg)
{
    EmuInstance* inst = getEmuInstance();
    if (!inst || !inst->getEmuThread()->emuIsActive())
    {
        errCode = kErrNotActive;
        errMsg = "Emulation is not active";
        return {};
    }

    QString screen = params.value("screen").toString("both").trimmed().toLower();
    if (screen != "both" && screen != "top" && screen != "bottom")
    {
        errCode = kErrInvalidParams;
        errMsg = "Invalid 'screen' (expected both, top, or bottom)";
        return {};
    }

    QImage topImg;
    QImage bottomImg;
    bool ok = false;
    QString innerErr;

    inst->getEmuThread()->runOnEmuThread([&]() {
        NDS* nds = inst->nds;
        if (!nds)
        {
            innerErr = "NDS core not available";
            return;
        }

        QMutexLocker locker(&inst->renderLock);
        void* topbuf = nullptr;
        void* bottombuf = nullptr;
        if (nds->GPU.GetFramebuffers(&topbuf, &bottombuf))
        {
            if (topbuf && bottombuf)
            {
                topImg = QImage(256, 192, QImage::Format_RGB32);
                bottomImg = QImage(256, 192, QImage::Format_RGB32);
                std::memcpy(topImg.bits(), topbuf, 256 * 192 * 4);
                std::memcpy(bottomImg.bits(), bottombuf, 256 * 192 * 4);
                ok = true;
            }
            else
            {
                innerErr = "Software framebuffers are null";
            }
        }
        else
        {
#ifdef OGLRENDERER_ENABLED
            if (!topbuf)
            {
                innerErr = "OpenGL texture pointer is null";
                return;
            }
            inst->makeCurrentGL();
            GLuint texid = *static_cast<GLuint*>(topbuf);
            GLint prevTex = 0;
            glGetIntegerv(GL_TEXTURE_BINDING_2D_ARRAY, &prevTex);
            glBindTexture(GL_TEXTURE_2D_ARRAY, texid);

            GLint tw = 0, th = 0;
            glGetTexLevelParameteriv(GL_TEXTURE_2D_ARRAY, 0, GL_TEXTURE_WIDTH, &tw);
            glGetTexLevelParameteriv(GL_TEXTURE_2D_ARRAY, 0, GL_TEXTURE_HEIGHT, &th);

            if (tw > 0 && th > 0)
            {
                size_t layerBytes = static_cast<size_t>(tw) * static_cast<size_t>(th) * 4;
                std::vector<u8> pixels(layerBytes * 2);
                glGetTexImage(GL_TEXTURE_2D_ARRAY, 0, GL_BGRA, GL_UNSIGNED_BYTE, pixels.data());

                topImg = QImage(tw, th, QImage::Format_RGB32);
                bottomImg = QImage(tw, th, QImage::Format_RGB32);
                std::memcpy(topImg.bits(), pixels.data(), layerBytes);
                std::memcpy(bottomImg.bits(), pixels.data() + layerBytes, layerBytes);
                ok = true;
            }
            else
            {
                innerErr = "OpenGL framebuffer texture has zero dimensions";
            }

            glBindTexture(GL_TEXTURE_2D_ARRAY, static_cast<GLuint>(prevTex));
#else
            innerErr = "OpenGL renderer is not enabled";
#endif
        }
    });

    if (!ok)
    {
        errCode = kErrOperationFailed;
        errMsg = innerErr.isEmpty() ? "Failed to capture framebuffer" : innerErr;
        return {};
    }

    QImage outImg;
    if (screen == "top")
    {
        outImg = topImg;
    }
    else if (screen == "bottom")
    {
        outImg = bottomImg;
    }
    else
    {
        int w = std::max(topImg.width(), bottomImg.width());
        int h = topImg.height() + bottomImg.height();
        outImg = QImage(w, h, QImage::Format_RGB32);
        outImg.fill(Qt::black);
        QPainter painter(&outImg);
        painter.drawImage(0, 0, topImg);
        painter.drawImage(0, topImg.height(), bottomImg);
    }

    int maxWidth = params.value("max_width").toInt(0);
    if (maxWidth > 0 && outImg.width() > maxWidth)
    {
        outImg = outImg.scaledToWidth(maxWidth, Qt::SmoothTransformation);
    }

    QByteArray pngBytes;
    QBuffer buffer(&pngBytes);
    buffer.open(QIODevice::WriteOnly);
    if (!outImg.save(&buffer, "PNG"))
    {
        errCode = kErrOperationFailed;
        errMsg = "Failed to encode PNG screenshot";
        return {};
    }

    QJsonObject res;
    res["width"] = outImg.width();
    res["height"] = outImg.height();
    res["screen"] = screen;
    res["mime_type"] = "image/png";
    res["data_base64"] = QString::fromLatin1(pngBytes.toBase64());
    return res;
}
